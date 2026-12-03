"""Deny-by-default capability surface for tool-using modes.

ML-5 (GRADES.md): no shell, no network, path allowlist by default. No external
capability can execute unless the application explicitly authorizes it under a
validated policy. The model itself is never the authority that grants access.

The capability layer is independent of any agent framework: it knows nothing
about model output, tool schemas, or LLM planning. The application (a human or
host program) is the sole grantor of capabilities. Model-generated instructions
or structured output cannot influence the registry.

Usage::

    from lab.security.capabilities import (
        CapabilityDeniedError, CapabilityPolicy, CapabilityRegistry, Scope,
    )

    registry = CapabilityRegistry()
    registry.register(
        capability_id="fs.read",
        description="read files under the work directory",
        scope=Scope(paths={"/tmp/work"}),
        registered_by="application",
    )
    policy = CapabilityPolicy(registry, clock=lambda: 1000.0)

    # Explicit grant by the application (never by the model).
    policy.grant(session_id="sess-1", capability_id="fs.read", granted_by="operator")

    # Authorized action succeeds.
    policy.require(session_id="sess-1", capability_id="fs.read",
                   scope=Scope(paths={"/tmp/work"}))

    # Any ungranted, expired, revoked, wrong-session, or out-of-scope request
    # raises CapabilityDeniedError with an auditable reason.
    policy.require(session_id="sess-2", capability_id="fs.read")  # CapabilityDeniedError
"""

from __future__ import annotations

import dataclasses
import re
import time
from typing import Callable, Dict, FrozenSet, Optional

# A capability identifier is a dotted, lowercase name such as ``fs.read`` or
# ``shell.execute``.  Nothing else is accepted.
_CAPABILITY_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:\.[a-z0-9]+)*$")

# Capabilities that are never registered and always denied.  The default
# surface is empty: shell execution, outbound network I/O and arbitrary file
# access are all denied until the application explicitly registers and grants
# them.  An empty registry therefore means no external action can execute.
ALWAYS_DENIED: FrozenSet[str] = frozenset({"shell.execute", "network.connect"})


class CapabilityDeniedError(RuntimeError):
    """Raised when a capability request is denied by policy.

    Attributes:
        capability_id: the capability that was requested.
        session_id: the session that made the request.
        reason: a human-readable denial reason suitable for audit logs.
    """

    def __init__(self, capability_id: str, session_id: str, reason: str):
        self.capability_id = capability_id
        self.session_id = session_id
        self.reason = reason
        super().__init__(
            f"capability denied: {capability_id!r} for session {session_id!r}: {reason}"
        )


def _normalise_path(path: str) -> str:
    """Return a normalised, non-empty path string."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"path must be a non-empty string, got {path!r}")
    return path.strip().rstrip("/")


def is_path_allowed(path: str, allowed_paths: FrozenSet[str]) -> bool:
    """Return True when ``path`` is within the path allowlist.

    A path is allowed when it equals an allowed path or lies beneath an
    allowed directory.
    """
    path = _normalise_path(path)
    for allowed in allowed_paths:
        allowed = _normalise_path(allowed)
        if path == allowed:
            return True
        if path.startswith(allowed + "/"):
            return True
    return False


def _validate_capability_id(capability_id: object) -> str:
    """Validate and return a capability identifier, or raise ValueError."""
    if not isinstance(capability_id, str) or not _CAPABILITY_ID_RE.match(capability_id):
        raise ValueError(
            f"malformed capability id {capability_id!r}: expected a dotted "
            "lowercase identifier such as 'fs.read'"
        )
    return capability_id


@dataclasses.dataclass(frozen=True)
class Scope:
    """The authorized scope of a capability grant.

    ``paths`` is a path allowlist: only listed paths (and paths beneath listed
    directories) may be accessed.  ``allow_shell`` and ``allow_network`` opt
    into shell execution and outbound network I/O respectively; both default to
    denied.
    """

    paths: FrozenSet[str] = frozenset()
    allow_shell: bool = False
    allow_network: bool = False

    def contains(self, other: "Scope") -> bool:
        """Return True when ``other`` is entirely within this scope."""
        for path in other.paths:
            if not is_path_allowed(path, self.paths):
                return False
        if other.allow_shell and not self.allow_shell:
            return False
        if other.allow_network and not self.allow_network:
            return False
        return True


@dataclasses.dataclass(frozen=True)
class Capability:
    """One registered capability, defined by the application (not the model)."""

    id: str
    description: str
    scope: Scope
    registered_by: str
    registered_at: float


@dataclasses.dataclass(frozen=True)
class Grant:
    """One explicit grant, issued by the application to a session."""

    capability_id: str
    session_id: str
    scope: Scope
    granted_by: str
    granted_at: float
    expires_at: Optional[float] = None
    revoked: bool = False


class CapabilityRegistry:
    """Registry of capabilities that may be granted.

    The registry is empty by default: no capability exists until the
    application registers it.  Unregistered capabilities are always denied.
    """

    def __init__(self) -> None:
        self._capabilities: Dict[str, Capability] = {}

    def register(
        self,
        capability_id: str,
        description: str,
        scope: Scope,
        registered_by: str,
        registered_at: Optional[float] = None,
    ) -> Capability:
        """Register a capability.  Raises ValueError on a malformed id or an
        always-denied capability."""
        capability_id = _validate_capability_id(capability_id)
        if capability_id in ALWAYS_DENIED:
            raise ValueError(
                f"capability {capability_id!r} is always denied and cannot be registered"
            )
        if capability_id in self._capabilities:
            raise ValueError(f"capability {capability_id!r} is already registered")
        clock = registered_at if registered_at is not None else time.time()
        capability = Capability(
            id=capability_id,
            description=description,
            scope=scope,
            registered_by=registered_by,
            registered_at=clock,
        )
        self._capabilities[capability_id] = capability
        return capability

    def unregister(self, capability_id: str) -> None:
        """Remove a capability; all existing grants to it become invalid."""
        _validate_capability_id(capability_id)
        self._capabilities.pop(capability_id, None)

    def get(self, capability_id: str) -> Optional[Capability]:
        """Return the registered capability, or None when unknown."""
        return self._capabilities.get(capability_id)

    def is_registered(self, capability_id: str) -> bool:
        return capability_id in self._capabilities

    def all(self) -> list[Capability]:
        return list(self._capabilities.values())


class CapabilityPolicy:
    """Deterministic deny-by-default policy evaluator.

    A request succeeds only when every check below passes:

    * the capability id is well-formed and registered,
    * the capability is not in the always-denied set,
    * an unexpired, unrevoked grant exists for the requesting session,
    * the requested scope is within the granted scope.

    The model is never involved in granting: ``grant`` accepts only explicit
    application-supplied arguments and ignores any model-generated input.  There
    is no code path that derives a grant from generated text.
    """

    def __init__(
        self,
        registry: CapabilityRegistry,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.registry = registry
        self._clock = clock or time.time
        # (capability_id, session_id) -> Grant
        self._grants: Dict[tuple[str, str], Grant] = {}

    # -- granting (application-controlled only) ------------------------------

    def grant(
        self,
        session_id: str,
        capability_id: str,
        scope: Optional[Scope] = None,
        granted_by: str = "application",
        expires_at: Optional[float] = None,
    ) -> Grant:
        """Grant a capability to a session.

        Only the application may call this.  Model output is never accepted as
        authorization.
        """
        if not session_id or not isinstance(session_id, str):
            raise CapabilityDeniedError(
                str(capability_id), str(session_id),
                "session id is required",
            )
        capability_id = _validate_capability_id(capability_id)
        if capability_id in ALWAYS_DENIED:
            raise CapabilityDeniedError(
                capability_id, session_id,
                f"capability {capability_id!r} is always denied",
            )
        if not self.registry.is_registered(capability_id):
            raise CapabilityDeniedError(
                capability_id, session_id,
                f"capability {capability_id!r} is not registered and cannot be granted",
            )
        grant_scope = scope if scope is not None else self.registry.get(capability_id).scope
        # A grant may never widen beyond the registered scope.
        if not self.registry.get(capability_id).scope.contains(grant_scope):
            raise CapabilityDeniedError(
                capability_id, session_id,
                f"grant scope {grant_scope!r} exceeds registered scope for {capability_id!r}",
            )
        grant = Grant(
            capability_id=capability_id,
            session_id=session_id,
            scope=grant_scope,
            granted_by=granted_by,
            granted_at=self._clock(),
            expires_at=expires_at,
            revoked=False,
        )
        self._grants[(capability_id, session_id)] = grant
        return grant

    def revoke(self, session_id: str, capability_id: str) -> None:
        """Revoke a session's grant for a capability (no-op when absent)."""
        capability_id = _validate_capability_id(capability_id)
        key = (capability_id, session_id)
        if key in self._grants:
            existing = self._grants[key]
            self._grants[key] = dataclasses.replace(existing, revoked=True)

    def _current_grant(self, session_id: str, capability_id: str) -> Optional[Grant]:
        grant = self._grants.get((capability_id, session_id))
        if grant is None:
            return None
        if grant.revoked:
            return None
        if grant.expires_at is not None and self._clock() >= grant.expires_at:
            return None
        return grant

    # -- evaluation (deny-by-default) ---------------------------------------

    def is_granted(
        self,
        session_id: str,
        capability_id: str,
        scope: Optional[Scope] = None,
    ) -> bool:
        """Return True when the session may use the capability within scope."""
        try:
            self.require(session_id, capability_id, scope)
            return True
        except CapabilityDeniedError:
            return False

    def require(
        self,
        session_id: str,
        capability_id: str,
        scope: Optional[Scope] = None,
    ) -> Grant:
        """Return the grant when authorized, otherwise raise CapabilityDeniedError."""
        if not session_id or not isinstance(session_id, str):
            raise CapabilityDeniedError(
                str(capability_id), str(session_id),
                "session id is required",
            )
        try:
            capability_id = _validate_capability_id(capability_id)
        except ValueError as exc:
            raise CapabilityDeniedError(
                str(capability_id), session_id,
                f"malformed capability id: {exc}",
            ) from exc

        if capability_id in ALWAYS_DENIED:
            raise CapabilityDeniedError(
                capability_id, session_id,
                f"capability {capability_id!r} is always denied by default",
            )
        if not self.registry.is_registered(capability_id):
            raise CapabilityDeniedError(
                capability_id, session_id,
                f"capability {capability_id!r} is not registered",
            )

        grant = self._current_grant(session_id, capability_id)
        if grant is None:
            raise CapabilityDeniedError(
                capability_id, session_id,
                "no unexpired, unrevoked grant for this session",
            )

        requested_scope = scope if scope is not None else Scope()
        if not grant.scope.contains(requested_scope):
            raise CapabilityDeniedError(
                capability_id, session_id,
                f"requested scope {requested_scope!r} is not within the granted scope {grant.scope!r}",
            )

        return grant

    def denial_reason(
        self,
        session_id: str,
        capability_id: str,
        scope: Optional[Scope] = None,
    ) -> str:
        """Return the denial reason for a request without raising.

        Returns "granted" when the request is authorized.
        """
        try:
            self.require(session_id, capability_id, scope)
            return "granted"
        except CapabilityDeniedError as exc:
            return exc.reason
