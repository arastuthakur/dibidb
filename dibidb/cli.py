"""Run the DiBiDB server from an installed Python package."""

from __future__ import annotations

import argparse
import os

from dibidb.http_security import is_loopback


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the DiBiDB REST API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--data-dir", default=os.environ.get("VECTOR_DB_DATA", "./data"))
    args = parser.parse_args()
    token = os.environ.get("DIBIDB_API_KEY")
    if not token and not is_loopback(args.host):
        parser.error("set DIBIDB_API_KEY before binding to a non-loopback address")
    try:
        from dibidb.server import create_app

        app = create_app(data_dir=args.data_dir, api_key=token)
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(app, host=args.host, port=args.port, workers=1, proxy_headers=False, limit_concurrency=32)
