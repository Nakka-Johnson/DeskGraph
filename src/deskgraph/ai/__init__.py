"""AI layer: RFQ copilot, MCP server, agent harness, guardrails.

This layer never imports the lower layers (decision D-05): it reaches pricing,
quotes and lineage only through the HTTP API, so validation, role checks and
audit can't be bypassed. It never produces a number itself (D-03).
"""
