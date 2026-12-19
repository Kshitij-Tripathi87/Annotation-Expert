"""Seed one isolated test organization, project, policy, and user (no plaintext secrets printed)."""
from __future__ import annotations

import os
import sys

from cvat_harness.server.db import (
    Membership,
    Organization,
    Project,
    ProjectPolicy,
    SaaSDatabase,
    User,
)


def main() -> int:
    db_url = os.environ.get("PVH_DATABASE_URL")
    if not db_url:
        print("Set PVH_DATABASE_URL before seeding", file=sys.stderr)
        return 2
    db = SaaSDatabase(db_url)
    db.create_all()
    with db.Session.begin() as s:
        if s.get(Organization, "org-trial") is None:
            s.add(Organization(id="org-trial", name="Trial Organization", status="active"))
        if s.get(User, "user-trial-1") is None:
            s.add(User(id="user-trial-1", subject="trial-annotator-1", status="active"))
        if s.get(Project, "proj-trial-1") is None:
            s.add(Project(id="proj-trial-1", organization_id="org-trial", name="Trial Inspection Project"))
            s.add(ProjectPolicy(organization_id="org-trial", project_id="proj-trial-1", max_frames_per_run=3000))
        if not s.query(Membership).filter_by(user_id="user-trial-1", organization_id="org-trial").first():
            s.add(
                Membership(
                    user_id="user-trial-1",
                    organization_id="org-trial",
                    role="annotator",
                    project_ids=["proj-trial-1"],
                )
            )
    print("Seeded org-trial / proj-trial-1 / user-trial-1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
