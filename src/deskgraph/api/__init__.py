"""HTTP service over the pricing core: pricing, quotes, approvals, lineage and audit.

Run it with ``uv run uvicorn deskgraph.api.app:app_from_env --factory``. With
``DESKGRAPH_DATABASE_URL`` set, quotes live in Postgres; otherwise in memory.
"""
