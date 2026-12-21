"""Multi-sensor defense-tech dataset catalog, ingestion validators, and CVAT converters."""
from __future__ import annotations

from .catalog import DATASET_CATALOG, DatasetSpec, LicenseTier, SensorModality, TaskKind, get_dataset_spec
from .converters import (
    DatasetAnnotation,
    DatasetFrame,
    DatasetSlice,
    build_2d_contextual_zip,
    build_3d_option2_zip,
    export_cvat_xml_1_1,
    export_generic_tsv_audio,
    load_anti_uav_sequence,
    load_coco_slice,
    load_cvat_xml_1_1,
    load_dut_parquet_slice,
    load_voc_slice,
    load_yolo_slice,
)
from .manifests import build_jsonl_manifest, validate_cvat_backup_zip
from .validators import (
    ConversionReport,
    LicensePolicyError,
    ThermalInspection,
    assert_homogeneous_task_media,
    assert_license_allowed,
    inspect_and_normalize_thermal,
    validate_3d_archive_sidecars,
    validate_and_normalize_pcd,
    validate_file_for_ingestion,
)

__all__ = [
    "ConversionReport",
    "DATASET_CATALOG",
    "DatasetAnnotation",
    "DatasetFrame",
    "DatasetSlice",
    "DatasetSpec",
    "LicensePolicyError",
    "LicenseTier",
    "SensorModality",
    "TaskKind",
    "ThermalInspection",
    "assert_homogeneous_task_media",
    "assert_license_allowed",
    "build_2d_contextual_zip",
    "build_3d_option2_zip",
    "build_jsonl_manifest",
    "export_cvat_xml_1_1",
    "export_generic_tsv_audio",
    "get_dataset_spec",
    "inspect_and_normalize_thermal",
    "load_anti_uav_sequence",
    "load_coco_slice",
    "load_cvat_xml_1_1",
    "load_dut_parquet_slice",
    "load_voc_slice",
    "load_yolo_slice",
    "validate_3d_archive_sidecars",
    "validate_and_normalize_pcd",
    "validate_cvat_backup_zip",
    "validate_file_for_ingestion",
]
