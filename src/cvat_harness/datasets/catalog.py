"""Canonical catalog of Tier 1-3 defense-tech and multi-sensor CVAT datasets.

Encodes license segregation (commercial-permissive vs. non-commercial evaluation),
regional download friction, sensor modalities, task separation, and ingestion formats.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field


class LicenseTier(str, enum.Enum):
    PERMISSIVE_COMMERCIAL = "permissive_commercial"
    NON_COMMERCIAL_EVAL = "non_commercial_eval"
    RESEARCH_VERIFY = "research_verify"


class TaskKind(str, enum.Enum):
    IMAGE_2D = "2d"
    VIDEO = "video"
    LIDAR_3D = "3d"
    AUDIO_1D = "audio"


class SensorModality(str, enum.Enum):
    RGB = "rgb"
    LWIR_THERMAL = "lwir_thermal"
    MWIR_THERMAL = "mwir_thermal"
    NIR = "nir"
    LIDAR_PCD = "lidar_pcd"
    SAR_XBAND = "sar_xband"
    FMCW_RADAR = "fmcw_radar"
    EVENT_CAMERA = "event_camera"
    AUDIO_WAV = "audio_wav"


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    display_name: str
    tier: str  # tier1 | tier2 | tier3
    task_kind: TaskKind
    modalities: tuple[SensorModality, ...]
    default_cvat_format: str
    license_id: str
    license_tier: LicenseTier
    labels: tuple[str, ...] = ()
    recommended_min_area: int = 16
    low_light_enhance_default: bool = False
    requires_agc_check: bool = False
    has_regional_download_friction: bool = False
    cloud_uri: str | None = None
    source_url: str = ""
    notes: str = ""
    related_context_supported: bool = False
    extra: dict[str, str] = field(default_factory=dict)


DATASET_CATALOG: dict[str, DatasetSpec] = {
    # ---- Tier 1: Fast CI/CD & Live Browser Smoke Pack (< 5 GB) ----
    "hit_uav": DatasetSpec(
        dataset_id="hit_uav",
        display_name="HIT-UAV High-Altitude Thermal",
        tier="tier1",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.LWIR_THERMAL,),
        default_cvat_format="coco",
        license_id="CC-BY-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("person", "car", "bicycle", "other_vehicle"),
        recommended_min_area=12,
        requires_agc_check=True,
        source_url="https://github.com/suojiashun/hit-uav-infrared-thermal-dataset",
        notes="Supports standard HBB + oriented OBB (COCO JSON / VOC XML).",
    ),
    "military_uav_yolo": DatasetSpec(
        dataset_id="military_uav_yolo",
        display_name="Multi-Class Military UAV Object Detection",
        tier="tier1",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.RGB,),
        default_cvat_format="yolo",
        license_id="VERIFY-SOURCE",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        labels=("tank", "drone", "soldier", "people"),
        recommended_min_area=12,
        source_url="https://data.mendeley.com/datasets/9z7yrcrpjk",
        notes="Originally annotated in CVAT and exported to YOLO.",
    ),
    "anti_uav": DatasetSpec(
        dataset_id="anti_uav",
        display_name="Anti-UAV / CST Anti-UAV Thermal Tracking",
        tier="tier1",
        task_kind=TaskKind.VIDEO,
        modalities=(SensorModality.LWIR_THERMAL, SensorModality.RGB),
        default_cvat_format="cvat_xml",
        license_id="RESEARCH-EVAL",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        labels=("drone",),
        recommended_min_area=8,
        requires_agc_check=True,
        source_url="https://github.com/HwangBo94/Anti-UAV410",
        notes="IR video sequences with exist=0/occlusion intervals; low-light enhance stays off by default.",
    ),
    "simuletic_swarm": DatasetSpec(
        dataset_id="simuletic_swarm",
        display_name="Simuletic Drone Swarm Sample",
        tier="tier1",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.RGB,),
        default_cvat_format="yolo",
        license_id="CC-BY-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("drone",),
        recommended_min_area=8,
        source_url="https://huggingface.co/datasets/Simuletic/Military-Drone-Swarm-Saturation-Attack-Dataset",
        notes="117 adverse-weather synthetic drone swarm images (620 boxes).",
    ),
    "simuletic_tank": DatasetSpec(
        dataset_id="simuletic_tank",
        display_name="Simuletic Battle Tank Sample",
        tier="tier1",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.RGB,),
        default_cvat_format="yolo",
        license_id="CC-BY-NC-SA-4.0",
        license_tier=LicenseTier.NON_COMMERCIAL_EVAL,
        labels=("tank",),
        recommended_min_area=10,
        source_url="https://www.kaggle.com/datasets/simuletic/uav-and-aerial-view-battle-tank-detection-dataset",
        notes="Non-commercial evaluation only; 99% of targets occupy <5% frame area.",
    ),
    "tno_multiband": DatasetSpec(
        dataset_id="tno_multiband",
        display_name="TNO Multiband Collection (Core)",
        tier="tier1",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.LWIR_THERMAL, SensorModality.NIR, SensorModality.RGB),
        default_cvat_format="2d_related_images",
        license_id="RESEARCH-TNO",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        labels=("person", "vehicle", "vessel"),
        recommended_min_area=16,
        requires_agc_check=True,
        related_context_supported=True,
        source_url="https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029",
        notes="Primary LWIR frame with paired visual/NIR in related_images/{frame}/.",
    ),
    "ipid_subset": DatasetSpec(
        dataset_id="ipid_subset",
        display_name="IPID-Subset (Native CVAT XML Video)",
        tier="tier1",
        task_kind=TaskKind.VIDEO,
        modalities=(SensorModality.RGB,),
        default_cvat_format="cvat_xml",
        license_id="RESEARCH-VERIFY",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        labels=("pedestrian",),
        recommended_min_area=24,
        source_url="https://github.com/Drupad-DeV/Indian-Pedestrian-Intention-Dataset",
        notes="Validates lossless native CVAT XML 1.1 video track round-trip.",
    ),
    "mstar10": DatasetSpec(
        dataset_id="mstar10",
        display_name="MSTAR-10 Airborne X-Band SAR",
        tier="tier1",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.SAR_XBAND,),
        default_cvat_format="cvat_xml",
        license_id="AFRL-SDMS-PUBLIC",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        labels=("2S1", "BMP2", "BRDM2", "BTR60", "BTR70", "D7", "T62", "T72", "ZIL131", "ZSU234"),
        recommended_min_area=16,
        source_url="https://figshare.com/articles/figure/MSTAR-10_rar/27928455",
        notes="Convert SAR chips to 8-bit PNG/TIFF with CVAT tags/boxes.",
    ),
    "nuscenes_mini": DatasetSpec(
        dataset_id="nuscenes_mini",
        display_name="nuScenes v1.0-mini (3D LiDAR + 6 Cameras)",
        tier="tier1",
        task_kind=TaskKind.LIDAR_3D,
        modalities=(SensorModality.LIDAR_PCD, SensorModality.RGB, SensorModality.FMCW_RADAR),
        default_cvat_format="3d_option2",
        license_id="NUSCENES-NC",
        license_tier=LicenseTier.NON_COMMERCIAL_EVAL,
        labels=("vehicle", "pedestrian", "cyclist", "barrier"),
        related_context_supported=True,
        source_url="https://www.nuscenes.org/data/v1.0-mini.tgz",
        notes="Non-commercial eval only; requires binary float32 .pcd + invertible 3x3 intrinsics.",
    ),
    "itu_acoustic_drone": DatasetSpec(
        dataset_id="itu_acoustic_drone",
        display_name="ITU ARIS Acoustic Drone Dataset",
        tier="tier1",
        task_kind=TaskKind.AUDIO_1D,
        modalities=(SensorModality.AUDIO_WAV,),
        default_cvat_format="generic_tsv",
        license_id="CC-BY-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("drone", "background"),
        source_url="https://zenodo.org/records/22682339",
        notes="22,050 Hz mono 16-bit PCM WAV + Generic TSV 1.0 audio intervals.",
    ),
    "dut_anti_uav": DatasetSpec(
        dataset_id="dut_anti_uav",
        display_name="DUT Anti-UAV Detection & Tracking",
        tier="tier1",
        task_kind=TaskKind.VIDEO,
        modalities=(SensorModality.RGB,),
        default_cvat_format="cvat_xml",
        license_id="Apache-2.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("drone",),
        recommended_min_area=8,
        source_url="https://huggingface.co/datasets/aegean-ai/dut-anti-uav",
        notes="HuggingFace parquet shards with frames+boxes embedded: detection-parquet/{train,val,test}/*.parquet and tracking-parquet/video01..20.parquet (convert to CVAT frames on ingest); tracking-preview/*.mp4 are previews only, plus detection/*.zip and tracking/Anti-UAV-Tracking-V0.zip archives.",
    ),
    "thermal_drone_augmented": DatasetSpec(
        dataset_id="thermal_drone_augmented",
        display_name="Thermal Drone Detection Dataset (Augmented)",
        tier="tier1",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.LWIR_THERMAL,),
        default_cvat_format="yolo",
        license_id="CC-BY-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("drone",),
        recommended_min_area=8,
        requires_agc_check=True,
        source_url="https://zenodo.org/records/15633098",
        notes="527 MB YOLOv11 archive directly downloadable from Zenodo.",
    ),
    "openearthmap_sar": DatasetSpec(
        dataset_id="openearthmap_sar",
        display_name="OpenEarthMap-SAR (DFC25 Track 1)",
        tier="tier2",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.SAR_XBAND, SensorModality.RGB),
        default_cvat_format="datumaro",
        license_id="CC-BY-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("building", "road", "water", "vegetation", "barren"),
        source_url="https://zenodo.org/records/14619797",
        notes="High-resolution Umbra SAR + optical land-cover segmentation benchmark (~8.9 GB DFC25).",
    ),
    "sarlo_80": DatasetSpec(
        dataset_id="sarlo_80",
        display_name="ONERA SARLO-80 (80 cm Slant SAR)",
        tier="tier2",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.SAR_XBAND,),
        default_cvat_format="cvat_xml",
        license_id="CC-BY-NC-SA-4.0",
        license_tier=LicenseTier.NON_COMMERCIAL_EVAL,
        labels=("structure", "vehicle", "vessel"),
        source_url="https://huggingface.co/datasets/ONERA/SARLO-80",
        notes="Non-commercial eval only; 80 cm Umbra SAR shards (~1.6 GB each; supports HTTP Range sampling).",
    ),
    "visdrone_mot": DatasetSpec(
        dataset_id="visdrone_mot",
        display_name="VisDrone-MOT Aerial Video Tracking",
        tier="tier2",
        task_kind=TaskKind.VIDEO,
        modalities=(SensorModality.RGB,),
        default_cvat_format="mot",
        license_id="CC-BY-NC-SA-3.0",
        license_tier=LicenseTier.NON_COMMERCIAL_EVAL,
        labels=("pedestrian", "people", "bicycle", "car", "van", "truck", "bus", "motor"),
        recommended_min_area=10,
        source_url="https://huggingface.co/datasets/Voxel51/visdrone-mot",
        notes="Non-commercial eval only; aerial multi-object video tracking benchmark.",
    ),
    "hrsid": DatasetSpec(
        dataset_id="hrsid",
        display_name="HRSID High-Resolution SAR Ship Segmentation",
        tier="tier2",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.SAR_XBAND,),
        default_cvat_format="coco",
        license_id="RESEARCH-EVAL",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        labels=("ship",),
        recommended_min_area=10,
        source_url="https://github.com/RSIA-LIESMARS-WHU/HRSID",
        notes="High-resolution SAR ship detection & instance segmentation; verify license before commercial use.",
    ),
    "pandaset": DatasetSpec(
        dataset_id="pandaset",
        display_name="PandaSet 3D LiDAR + 6-Camera RGB (Scale AI / Hesai)",
        tier="tier2",
        task_kind=TaskKind.LIDAR_3D,
        modalities=(SensorModality.LIDAR_PCD, SensorModality.RGB),
        default_cvat_format="3d_option2",
        license_id="PANDASET-COMMERCIAL",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("Car", "Pickup Truck", "Pedestrian", "Bicycle", "Bus", "Other Vehicle"),
        related_context_supported=True,
        source_url="https://huggingface.co/datasets/georghess/pandaset",
        notes="No-cost commercial license; 103 sequences (10 Hz 360-deg LiDAR + front/surround RGB + persistent UUID 3D cuboids).",
    ),
    # ---- Tier 2: Multimodal Adverse-Weather & Defense ISR Suite (10-80 GB) ----
    "flir_adas_v2": DatasetSpec(
        dataset_id="flir_adas_v2",
        display_name="Teledyne FLIR ADAS v2",
        tier="tier2",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.LWIR_THERMAL, SensorModality.RGB),
        default_cvat_format="coco",
        license_id="FLIR-TOS",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        labels=("person", "bike", "car", "motor", "bus", "truck"),
        requires_agc_check=True,
        related_context_supported=True,
        source_url="https://adas-dataset-v2.flirconservator.com/#downloadguide",
        notes="Mixes 14-bit uint16 TIFF and 8-bit TIFFs; AGC audit mandatory.",
    ),
    "wads": DatasetSpec(
        dataset_id="wads",
        display_name="WADS Winter Adverse Driving",
        tier="tier2",
        task_kind=TaskKind.LIDAR_3D,
        modalities=(SensorModality.LIDAR_PCD,),
        default_cvat_format="kitti",
        license_id="CC-BY-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("active_falling_snow", "accumulated_snow", "vehicle", "pedestrian"),
        source_url="https://digitalcommons.mtu.edu/wads/",
        notes="SemanticKITTI format with explicit falling-snow backscatter class.",
    ),
    "seraphim_drone": DatasetSpec(
        dataset_id="seraphim_drone",
        display_name="Seraphim Counter-UAS Drone Detection",
        tier="tier2",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.RGB,),
        default_cvat_format="yolo",
        license_id="CC-BY-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        labels=("drone",),
        recommended_min_area=8,
        source_url="https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset",
    ),
    "massmind": DatasetSpec(
        dataset_id="massmind",
        display_name="MassMIND Maritime LWIR",
        tier="tier2",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.LWIR_THERMAL,),
        default_cvat_format="datumaro",
        license_id="CC-BY-NC-SA-4.0",
        license_tier=LicenseTier.NON_COMMERCIAL_EVAL,
        labels=("sky", "water", "obstacle", "living_obstacle", "bridge", "self", "bg"),
        requires_agc_check=True,
        source_url="https://github.com/uml-marine-robotics/MassMIND",
        notes="16-bit raw thermal TIFFs; non-commercial eval only.",
    ),
    "dawn": DatasetSpec(
        dataset_id="dawn",
        display_name="DAWN Adverse Weather",
        tier="tier2",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.RGB,),
        default_cvat_format="voc",
        license_id="NON-COMMERCIAL",
        license_tier=LicenseTier.NON_COMMERCIAL_EVAL,
        labels=("person", "bicycle", "car", "motorcycle", "bus", "truck"),
        source_url="https://data.mendeley.com/datasets/766ygrbt8y/3",
    ),
    # ---- Tier 3: Full-Scale Cloud-Mounted Stress Suite (S3 JSONL Manifests) ----
    "m3ed": DatasetSpec(
        dataset_id="m3ed",
        display_name="M3ED Multi-Robot Event + LiDAR + Stereo",
        tier="tier3",
        task_kind=TaskKind.LIDAR_3D,
        modalities=(SensorModality.LIDAR_PCD, SensorModality.EVENT_CAMERA, SensorModality.RGB),
        default_cvat_format="manifest_jsonl",
        license_id="CC-BY-SA-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        cloud_uri="s3://m3ed-dist/",
        related_context_supported=True,
        source_url="https://registry.opendata.aws/m3ed/",
    ),
    "rareplanes": DatasetSpec(
        dataset_id="rareplanes",
        display_name="RarePlanes Satellite Aircraft",
        tier="tier3",
        task_kind=TaskKind.IMAGE_2D,
        modalities=(SensorModality.RGB,),
        default_cvat_format="manifest_jsonl",
        license_id="CC-BY-SA-4.0",
        license_tier=LicenseTier.PERMISSIVE_COMMERCIAL,
        cloud_uri="s3://rareplanes-public/",
        source_url="https://registry.opendata.aws/rareplanes/",
    ),
    "boreas": DatasetSpec(
        dataset_id="boreas",
        display_name="Boreas All-Season LiDAR + Radar",
        tier="tier3",
        task_kind=TaskKind.LIDAR_3D,
        modalities=(SensorModality.LIDAR_PCD, SensorModality.FMCW_RADAR, SensorModality.RGB),
        default_cvat_format="manifest_jsonl",
        license_id="VERIFY-BOREAS",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        cloud_uri="s3://boreas/",
        related_context_supported=True,
        source_url="https://registry.opendata.aws/boreas/",
    ),
    "lasher": DatasetSpec(
        dataset_id="lasher",
        display_name="LasHeR RGB-T Tracking",
        tier="tier3",
        task_kind=TaskKind.VIDEO,
        modalities=(SensorModality.RGB, SensorModality.LWIR_THERMAL),
        default_cvat_format="manifest_jsonl",
        license_id="RESEARCH-EVAL",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        has_regional_download_friction=True,
        source_url="https://github.com/BUGPLEASEOUT/LasHeR",
        notes="Hosted primarily on BaiduNetdisk/TeraBox; excluded from Tier 1 CI.",
    ),
    "uavdark135": DatasetSpec(
        dataset_id="uavdark135",
        display_name="UAVDark135 Nighttime UAV Tracking",
        tier="tier3",
        task_kind=TaskKind.VIDEO,
        modalities=(SensorModality.RGB,),
        default_cvat_format="manifest_jsonl",
        license_id="RESEARCH-EVAL",
        license_tier=LicenseTier.RESEARCH_VERIFY,
        has_regional_download_friction=True,
        low_light_enhance_default=False,
        source_url="https://vision4robotics.github.io/project/uavdark135/",
        notes="Baidu Drive friction outside China; keep low-light enhancement opt-in only.",
    ),
}


def get_dataset_spec(dataset_id: str) -> DatasetSpec:
    if dataset_id not in DATASET_CATALOG:
        raise KeyError(f"Unknown dataset_id {dataset_id!r}; available: {sorted(DATASET_CATALOG)}")
    return DATASET_CATALOG[dataset_id]
