"""Thin client for the Google Colab MCP server (colaboratory.googleapis.com).

Wraps the JSON-RPC 2.0 MCP endpoint plus the per-runtime HTTP file proxy so you
can programmatically create/run Colab runtimes, mount-ish access to Google Drive
files, and execute the TinyStories GPU training from outside Colab.

Authentication
--------------
The MCP endpoint requires a Bearer token. Obtain one through the Google OAuth 2.0
flow for the `https://www.googleapis.com/auth/cloud-platform` scope (or whatever
scope your Colab MCP grant requires), then set:

    COLAB_MCP_TOKEN=<your bearer token>

or pass ``token=...`` to :class:`ColabMCPClient`.

File transfers use the per-runtime HTTP proxy (``get_runtime`` returns
``connectionInfo.url`` + ``connectionInfo.token``). Upload with
``PUT {url}/api/contents/{path}`` and header
``X-Colab-Runtime-Proxy-Token: {token}``; download with ``GET {url}/files/{path}``.
The token expires ~1 hour after issuance; re-call ``get_runtime`` to refresh.

Usage
-----
    client = ColabMCPClient(token=os.environ["COLAB_MCP_TOKEN"])
    specs = client.list_runtime_specs()   # pick an eligible GPU spec
    runtime = client.create_runtime(specs[0]["name"])  # slow, quota-limited
    client.execute_code(runtime["name"], "!nvidia-smi")
    client.upload_file(runtime["name"], "local.py", "remote.py")
    client.delete_runtime(runtime["name"])  # when done
"""

from __future__ import annotations

import base64
import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"


class ColabMCPError(RuntimeError):
    """Raised when a Colab MCP call returns an error."""


class ColabMCPClient:
    """Client for the Colab MCP server and runtime HTTP file proxy."""

    def __init__(self, token: Optional[str] = None, timeout: int = 120) -> None:
        self.token = token or os.environ.get("COLAB_MCP_TOKEN", "")
        if not self.token:
            raise ColabMCPError(
                "No Colab MCP token. Set COLAB_MCP_TOKEN env var or pass token=."
            )
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            }
        )

    # -- MCP JSON-RPC --------------------------------------------------------

    def _mcp(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Call an MCP tool via the ``tools/call`` JSON-RPC method.

        The Colab MCP server advertises tools via ``tools/list`` but requires
        tool invocation through ``tools/call`` with ``name`` + ``arguments``.
        The response wraps output in ``result.content`` (a list of content
        items); we unwrap a single text item into a plain dict when possible.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/call",
            "params": {"name": method, "arguments": params},
        }
        resp = self._session.post(MCP_ENDPOINT, json=payload, timeout=self.timeout)
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            raise ColabMCPError(f"MCP {method} HTTP {resp.status_code}: {resp.text}") from exc
        data = resp.json()
        if "error" in data:
            raise ColabMCPError(f"MCP {method} error: {data['error']}")
        result = data.get("result", {})
        # Unwrap MCP content items: [{type: "text", text: "..."}] -> parsed JSON
        content = result.get("content", [])
        if content and isinstance(content, list):
            first = content[0]
            if isinstance(first, dict) and "text" in first:
                try:
                    return json.loads(first["text"])
                except json.JSONDecodeError:
                    return {"text": first["text"]}
        return result

    def list_runtime_specs(self) -> List[Dict[str, Any]]:
        """List available Colab runtime specs and user eligibility."""
        return self._mcp("list_runtime_specs", {}).get("runtimeSpecs", [])

    def get_subscription(self) -> Dict[str, Any]:
        """Get the user's Colab subscription tier (free / Pro / Pro+)."""
        return self._mcp("get_subscription", {})

    def list_runtimes(self) -> List[Dict[str, Any]]:
        """List the user's Colab runtimes (specs + connectionInfo)."""
        return self._mcp("list_runtimes", {}).get("runtimes", [])

    def create_runtime(self, runtime_spec: str, request_id: Optional[str] = None) -> Dict[str, Any]:
        """Create a Colab runtime and wait until it's ready.

        ``runtime_spec`` is a spec name from ``list_runtime_specs``.
        ``request_id`` must be a new UUID per creation; auto-generated if omitted.
        Creation is slow and quota-limited — reuse an existing runtime when possible.
        """
        params = {
            "runtime": {"runtimeSpec": runtime_spec},
            "requestId": request_id or str(uuid.uuid4()),
        }
        return self._mcp("create_runtime", params)

    def get_runtime(self, runtime_name: str) -> Dict[str, Any]:
        """Get a runtime, including spec and connectionInfo (file-proxy URL + token)."""
        return self._mcp("get_runtime", {"name": runtime_name})

    def delete_runtime(self, runtime_name: str) -> Dict[str, Any]:
        """Delete a runtime and everything on it (files, sessions, state)."""
        return self._mcp("delete_runtime", {"name": runtime_name})

    def create_session(self, runtime_name: str) -> Dict[str, Any]:
        """Open a Jupyter kernel session on a runtime; return its name."""
        return self._mcp(
            "create_session", {"runtime": runtime_name}
        )

    def delete_session(self, runtime_name: str, session_name: str) -> Dict[str, Any]:
        """Close a session, discarding its kernel state."""
        return self._mcp(
            "delete_session", {"runtime": runtime_name, "session": session_name}
        )

    def list_sessions(self, runtime_name: str) -> List[Dict[str, Any]]:
        """List open sessions on a runtime."""
        return self._mcp("list_sessions", {"runtime": runtime_name}).get(
            "sessions", []
        )

    def execute_code(
        self,
        runtime_name: str,
        code: str,
        session_name: Optional[str] = None,
        execution_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Python in a Colab runtime's Jupyter kernel.

        Targets ``session`` if given (reused/created), else opens a new session on
        the runtime. Pass a fresh ``execution_id`` per call (auto-generated if omitted).
        """
        target = session_name if session_name else runtime_name
        params: Dict[str, Any] = {
            "target": target,
            "code": code,
            "executionId": execution_id or str(uuid.uuid4()),
        }
        return self._mcp("execute_code", params)

    # -- runtime HTTP file proxy --------------------------------------------

    def _proxy(self, runtime_name: str) -> tuple[str, str]:
        """Return (proxy_url, proxy_token) for a runtime's file HTTP endpoint."""
        rt = self.get_runtime(runtime_name)
        conn = rt.get("connectionInfo", {})
        url = conn.get("url")
        token = conn.get("token")
        if not url or not token:
            raise ColabMCPError(f"runtime {runtime_name} has no connectionInfo yet")
        return url, token

    def upload_file(
        self,
        runtime_name: str,
        local_path: str | Path,
        remote_path: str,
        chunk_size: int = 50 * 1024 * 1024,
    ) -> None:
        """Upload a file to the runtime via the HTTP proxy (base64, chunked >50 MB)."""
        url, token = self._proxy(runtime_name)
        local_path = Path(local_path)
        data = local_path.read_bytes()
        total = len(data)
        headers = {"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"}
        if total <= chunk_size:
            body = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(data).decode("ascii"),
            }
            resp = self._session.put(
                f"{url}/api/contents/{remote_path}", json=body, headers=headers, timeout=self.timeout
            )
            resp.raise_for_status()
            return
        # Chunked upload for large files.
        n_chunks = (total + chunk_size - 1) // chunk_size
        for i in range(n_chunks):
            start = i * chunk_size
            piece = data[start : start + chunk_size]
            body: Dict[str, Any] = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(piece).decode("ascii"),
                "chunk": i + 1,
            }
            if i == n_chunks - 1:
                body["chunk"] = -1
            resp = self._session.put(
                f"{url}/api/contents/{remote_path}", json=body, headers=headers, timeout=self.timeout
            )
            resp.raise_for_status()

    def download_file(self, runtime_name: str, remote_path: str, out_path: str | Path) -> None:
        """Download a file from the runtime via the HTTP proxy."""
        url, token = self._proxy(runtime_name)
        headers = {"X-Colab-Runtime-Proxy-Token": token}
        resp = self._session.get(f"{url}/files/{remote_path}", headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        Path(out_path).write_bytes(resp.content)
