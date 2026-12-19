"""Bootstrap database schema and verify required cloud test environment variables."""
from __future__ import annotations

import os
import sys

from cvat_harness.server.db import SaaSDatabase


def main() -> int:
    db_url = os.environ.get("PVH_DATABASE_URL")
    if not db_url:
        print("Set PVH_DATABASE_URL (e.g. postgresql+psycopg://...)", file=sys.stderr)
        return 2
    db = SaaSDatabase(db_url)
    db.create_all()
    print("Schema initialized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
