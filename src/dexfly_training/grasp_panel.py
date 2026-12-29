"""Build floating-hand evaluation scenes from DexX-Force release shards."""

import io
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .dexx_force_reader import Dataset


def transform(position, quaternion, shift):
    poses = np.tile(np.eye(4, dtype=np.float32), (len(position), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_matrix()
    poses[:, :3, 3] = position + shift
    return poses


def scaled_asset(source, target, scale, up):
    """Scale the release collision meshes about the initial table contact."""
    if scale == 1:
        return source
    text = source.read_text()
    parts = re.findall(r'def Mesh "([^"]+)"', text)
    points = re.findall(r"point3f\[\] points = \[([^\]]+)\]", text)
    if not parts or len(parts) != len(points) or "xformOp:" in text:
        raise ValueError(f"Expected DexX-Force mesh parts in {source}")
    xyz = np.concatenate(
        [
            np.fromstring(re.sub(r"[()]", "", group), sep=",").reshape(-1, 3)
            for group in points
        ]
    )
    shift = (1 - scale) * float((xyz @ up).min()) * up
    xyz_text = ", ".join(str(float(v)) for v in shift)
    ops = "\n".join(
        f'''    over "{part}"
    {{
        double3 xformOp:translate = ({xyz_text})
        double3 xformOp:scale = ({scale}, {scale}, {scale})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}'''
        for part in parts
    )
    target.write_text(f"""#usda 1.0
(
    defaultPrim = "Object"
    metersPerUnit = 1
    upAxis = "Z"
    subLayers = [@{source}@]
)
over "Object"
{{
{ops}
}}
""")
    return target


def build_panel(root, output, index, joint_names, scales, modes, asset_root=None):
    """Read each selected episode once. Only generated files contain local paths."""
    root, output = root.resolve(), output.resolve()
    tasks = [t for t in json.loads(index.read_text()) if t["rollout_mode"] in modes]
    assets = {}
    if asset_root:
        from .data import read_cleaned_manifest

        assets = {
            (r["object_id"], r["case_id"]): Path(r["object_usd"])
            for r in read_cleaned_manifest(asset_root)
        }
    groups = {(size, mode): [] for size in scales for mode in modes}
    fields = [
        "timestamps_s",
        "joint_pos",
        "joint_names",
        "body_names",
        "body_pos",
        "body_quat_wxyz",
        "object_pos",
        "object_quat_wxyz",
        "object_mass_kg",
    ]
    with Dataset(root) as dataset:
        wanted = {t["episode_id"] for t in tasks}
        episodes = {
            r["episode_id"]: r
            for r in dataset.rows("dexonomy")
            if r["episode_id"] in wanted
        }
        for task in tasks:
            episode = task["episode_id"]
            row = episodes[episode]
            usd = (
                assets[row["object_id"], row["asset_id"].split("/")[-1]]
                if asset_root
                else root / row["object_asset"]
            )
            if not usd.is_file():
                raise FileNotFoundError(
                    f"{usd} missing. Run DexX-Force prepare_assets.py --usd --all"
                )
            z = dataset.rollout(row, fields=fields)
            meta = json.loads(dataset.read_bytes(row["reference_metadata"]))
            member = meta["preserved_references"]["retargeted_sharpa_reference"]
            with np.load(
                io.BytesIO(dataset.read_bytes(member)), allow_pickle=False
            ) as ref:
                order = [
                    ref["joint_names"].tolist().index(name) for name in joint_names
                ]
                closing = np.flatnonzero(ref["phase"].astype(str) == "CLOSE")
                if not len(closing) or closing[0] < 1:
                    raise ValueError(f"Missing pregrasp in {episode}")
                pregrasp = ref["joint_pos"][closing[0] - 1, order].tolist()
                anchor = ref["joint_pos"][closing[-1], order].tolist()
            hand = [
                i
                for i, name in enumerate(z["joint_names"])
                if name.startswith("right_")
            ]
            palm_id = z["body_names"].tolist().index("right_hand_C_MC")
            # Center the object horizontally and shift the source table to z=0.
            x, y = z["object_pos"][0, :2]
            shift = np.array([-x, -y, -0.415], dtype=np.float32)
            obj = transform(z["object_pos"], z["object_quat_wxyz"], shift)
            palm = transform(
                z["body_pos"][:, palm_id], z["body_quat_wxyz"][:, palm_id], shift
            )
            times = z["timestamps_s"].astype(np.float64)
            key = "arm_rollout/" + episode
            for size, scale in scales.items():
                base = output / size / task["task_id"]
                base.parent.mkdir(parents=True, exist_ok=True)
                wrist = palm.copy()
                wrist[:, :3, 3] += (scale - 1) * np.asarray(task["grasp_offset_m"])
                np.savez_compressed(
                    base.with_suffix(".npz"),
                    time_s=times - times[0],
                    joint_names=z["joint_names"][hand],
                    joint_reference_rad=z["joint_pos"][:, hand],
                    world_palm_reference_SE3=wrist,
                    world_object_reference_SE3=obj,
                )
                asset = scaled_asset(
                    usd, base.with_suffix(".usda"), scale, obj[0, 2, :3]
                )
                desc = {
                    "kind": "quick_hoi",
                    "key": key,
                    "hand_side": "right",
                    "object_usd": str(asset),
                    "reference": str(base.with_suffix(".npz")),
                    "object_model_id": row["object_id"],
                    "ground_height_m": 0.0,
                    "mass_kg": float(z["object_mass_kg"][0]),
                    "palm_zero_joint_offset_m": [0, 0, 0.2],
                }
                base.with_suffix(".json").write_text(json.dumps(desc, indent=2))
                groups[size, task["rollout_mode"]].append(
                    dict(
                        **task,
                        key=key,
                        source="dexonomy",
                        panel="grasp31",
                        reference=str(base.with_suffix(".json")),
                        object_id="dexonomy/" + row["object_id"],
                        pregrasp_q=pregrasp,
                        anchor_q=anchor,
                        anchor_frame=int(closing[-1]),
                        anchor_path=member,
                        grasp_type=row.get("grasp_type"),
                        reference_control_steps=len(times),
                    )
                )
    for (size, mode), rows in groups.items():
        if not rows:
            raise ValueError(f"No tasks for {mode}")
        (output / size / f"{mode}.json").write_text(json.dumps(rows, indent=2) + "\n")
