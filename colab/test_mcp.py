"""Verify Colab MCP connectivity: list runtimes, specs, subscription.

Uses the MCP ``tools/call`` protocol (the Colab MCP server advertises tools via
``tools/list`` but requires tool invocation through ``tools/call``).

Authentication: Colab MCP requires its own OAuth bearer token obtained by
signing in at https://colab.research.google.com. A gcloud access token
(cloud-platform scope) is NOT sufficient for tool calls — you will get 403
``insufficient authentication scopes``. Set COLAB_MCP_TOKEN to a Colab-issued
bearer token and re-run.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "colab")
from colab_mcp_client import ColabMCPClient, ColabMCPError


def main() -> int:
    token = os.environ.get("COLAB_MCP_TOKEN")
    if not token:
        print("ERROR: COLAB_MCP_TOKEN is not set.")
        print("")
        print("gcloud does NOT work for Colab MCP tool calls (wrong scopes / auth flow).")
        print("")
        print("To get a Colab MCP bearer token yourself:")
        print("  1. Sign in at https://colab.research.google.com")
        print("  2. Open a notebook, run a cell (this establishes your Colab session)")
        print("  3. Obtain a bearer token for the Colab MCP endpoint")
        print("  4. Set it and re-run:")
        print("     $env:COLAB_MCP_TOKEN='ya29.a0AfH...'   (PowerShell)")
        print("     set COLAB_MCP_TOKEN=ya29.a0AfH...     (CMD)")
        print("")
        print("Then re-run: .\\.venv\\Scripts\\python.exe colab/test_mcp.py")
        return 1

    client = ColabMCPClient(token=token)

    # 1) tools/list already proven working by constructor; try each tool call
    results = {}

    # Subscription
    try:
        sub = client.get_subscription()
        results["get_subscription"] = ("OK", sub)
    except ColabMCPError as exc:
        results["get_subscription"] = ("FAIL", str(exc))

    # Runtime specs
    try:
        specs = client.list_runtime_specs()
        gpu = [s for s in specs if "GPU" in str(s.get("accelerator", "")) or "T4" in str(s)]
        results["list_runtime_specs"] = (
            "OK",
            f"{len(specs)} specs, {len(gpu)} GPU-eligible",
        )
    except ColabMCPError as exc:
        results["list_runtime_specs"] = ("FAIL", str(exc))

    # Existing runtimes
    try:
        runtimes = client.list_runtimes()
        results["list_runtimes"] = ("OK", f"{len(runtimes)} runtimes")
    except ColabMCPError as exc:
        results["list_runtimes"] = ("FAIL", str(exc))

    print("\n=== Colab MCP connectivity results ===")
    for name, (status, detail) in results.items():
        print(f"  {name}: {status} — {detail}")

    any_ok = any(s == "OK" for s, _ in results.values())
    print("\nMCP connectivity", "OK" if any_ok else "NEEDS TOKEN FIX")
    return 0 if any_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
