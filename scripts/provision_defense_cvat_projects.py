"""Provision Tier 1 defense-tech CVAT sample projects and disposable canary into CVAT + DB.

Dry-run by default: pass ``--apply`` with ``CVAT_HOST`` and ``CVAT_TOKEN`` set to create real
CVAT projects/tasks and register hashed operator bearer tokens in ``ApiTokenRecord``.
No plaintext tokens or CVAT PATs are written into source files or settings.toml.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import secrets
from pathlib import Path

from cvat_harness.datasets.catalog import DATASET_CATALOG, LicenseTier, get_dataset_spec
from cvat_harness.datasets.validators import assert_license_allowed
from cvat_harness.server.db import (
    ApiTokenRecord,
    CvatConnection,
    CvatJobRecord,
    Membership,
    Organization,
    Project,
    SaaSDatabase,
    User,
)


def _issue_token_record(db: SaaSDatabase, *, org_id: str, project_ids: list[str], user_id: str) -> str:
    plaintext = secrets.token_urlsafe(32)
    digest = hashlib.sha256(plaintext.encode("ascii")).hexdigest()
    with db.Session.begin() as s:
        if s.get(Organization, org_id) is None:
            s.add(Organization(id=org_id, name=f"Defense Acceptance ({org_id})", status="active"))
        if s.get(User, user_id) is None:
            s.add(User(id=user_id, subject=user_id, status="active"))
        if not s.query(Membership).filter_by(user_id=user_id, organization_id=org_id).first():
            s.add(Membership(user_id=user_id, organization_id=org_id, role="annotator", project_ids=project_ids))
        s.add(
            ApiTokenRecord(
                token_digest=digest,
                user_id=user_id,
                organization_id=org_id,
                role="annotator",
                project_ids_json=project_ids,
                subject=user_id,
            )
        )
    return plaintext


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Provision Tier 1 defense CVAT sample projects & DB metadata")
    ap.add_argument("--db-url", default=os.environ.get("PVH_DATABASE_URL", "sqlite:///pvh_local.db"))
    ap.add_argument("--org-id", default="org-defense-trial")
    ap.add_argument("--user-id", default="trial-annotator-1")
    ap.add_argument("--datasets", nargs="*", default=["hit_uav", "military_uav_yolo", "anti_uav", "tno_multiband", "mstar10"])
    ap.add_argument("--commercial-check", action="store_true", help="Fail fast if any selected dataset is non-commercial")
    ap.add_argument("--images-dir", default=None, help="Optional local folder of images for disposable CVAT canary upload")
    ap.add_argument("--create-canary", action="store_true", help="Create one writable canary task with 5 harness attributes")
    ap.add_argument("--apply", action="store_true", help="Create live CVAT project/task and seed DB records")
    a = ap.parse_args(argv)

    specs = [get_dataset_spec(name) for name in a.datasets]
    if a.commercial_check:
        for spec in specs:
            assert_license_allowed(spec.license_tier, commercial_target=True)

    print("Selected datasets:")
    for spec in specs:
        print(
            f"  - {spec.dataset_id:20s} tier={spec.tier} kind={spec.task_kind.value:5s} "
            f"license={spec.license_tier.value:22s} format={spec.default_cvat_format}"
        )
    if not a.apply:
        print("Dry-run complete. Re-run with --apply (and CVAT_HOST + CVAT_TOKEN) to provision live.")
        return 0

    host = os.environ.get("CVAT_HOST", "").strip()
    token = os.environ.get("CVAT_TOKEN", "").strip()
    if not host or not token:
        raise SystemExit("CVAT_HOST and CVAT_TOKEN are required with --apply")

    db = SaaSDatabase(a.db_url)
    db.create_all()
    project_ids = [f"proj-{s.dataset_id}" for s in specs]
    with db.Session.begin() as s:
        if s.get(Organization, a.org_id) is None:
            s.add(Organization(id=a.org_id, name=f"Defense Acceptance ({a.org_id})", status="active"))
        for spec in specs:
            pid = f"proj-{spec.dataset_id}"
            if s.get(Project, pid) is None:
                s.add(Project(id=pid, organization_id=a.org_id, name=spec.display_name))
        if not s.query(CvatConnection).filter_by(organization_id=a.org_id, host=host).first():
            s.add(
                CvatConnection(
                    organization_id=a.org_id,
                    name="live-cvat",
                    host=host,
                    edition="online" if "cvat.ai" in host else "self_hosted",
                    secret_ref="env://CVAT_TOKEN",
                    allowed_project_ids=project_ids,
                    status="active",
                )
            )

    if a.create_canary:
        from cvat_harness.cvat_adapter import CvatSdkAdapter

        if not a.images_dir or not Path(a.images_dir).is_dir():
            raise SystemExit("--create-canary requires --images-dir pointing to sample images")
        imgs = sorted(str(p) for p in Path(a.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})[:20]
        if not imgs:
            raise SystemExit("No images found in --images-dir")
        adapter = CvatSdkAdapter(host=host, token=token)
        created = adapter.ensure_project_and_task(
            project_name="PVH Disposable HIT-UAV Canary",
            task_name="hit-uav-canary-writeback",
            labels=list(DATASET_CATALOG["hit_uav"].labels),
            image_paths=imgs,
            with_harness_attributes=True,
        )
        with db.Session.begin() as s:
            s.add(
                CvatJobRecord(
                    organization_id=a.org_id,
                    project_id="proj-hit_uav",
                    task_id=created["task_id"],
                    job_id=created["job_id"],
                    display_name="HIT-UAV Disposable Canary",
                    source_id="hit_uav",
                    frame_start=0,
                    frame_end=max(0, len(imgs) - 1),
                    task_kind="2d",
                    modality="lwir_thermal",
                    license_tier=LicenseTier.PERMISSIVE_COMMERCIAL.value,
                    writable_canary=True,
                )
            )
        print(f"Created writable canary: task={created['task_id']} job={created['job_id']}")

    issued = _issue_token_record(db, org_id=a.org_id, project_ids=project_ids, user_id=a.user_id)
    print("Operator bearer token created (store securely in Windows Credential Manager or PVH_USER_TOKEN).")
    print(f"PVH_USER_TOKEN_LENGTH={len(issued)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
