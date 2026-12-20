"""Read the static ground authored by SPIDER, independently of task_info plates."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def source_ground(sequences):
    if sequences and Path(sequences[0]).is_file():
        import json

        return {
            "policy": "per_environment_reference_ground",
            "records": [json.loads(Path(p).read_text())["ground_height_m"] for p in sequences],
            "extent_m": [2.0, 2.0],
        }
    records = []
    for directory in sequences:
        path = Path(directory) / "scene.xml"
        root = ET.parse(path).getroot()
        planes = [g for g in root.findall("./worldbody/geom") if g.get("type") == "plane"]
        if len(planes) != 1:
            raise ValueError(f"{path}: expected one source ground plane, found {len(planes)}")
        geom = planes[0]
        position = [float(v) for v in geom.get("pos", "0 0 0").split()]
        quat = [float(v) for v in geom.get("quat", "1 0 0 0").split()]
        if (
            len(position) != 3
            or quat != [1.0, 0.0, 0.0, 0.0]
            or any(geom.get(k) for k in ("euler", "axisangle", "xyaxes", "zaxis"))
        ):
            raise ValueError(f"{path}: tilted ground requires explicit scene import")
        records.append(
            {
                "scene_xml": str(path),
                "geom_name": geom.get("name"),
                "position_m": position,
                "type": "plane",
            }
        )
    if not records:
        raise ValueError("No source scenes")
    heights = [r["position_m"][2] for r in records]
    if not np.isfinite(heights).all() or not np.allclose(heights, heights[0], atol=1e-9, rtol=0):
        raise ValueError("Different source ground heights require separate evaluation batches")
    return {"policy": "source_scene_xml_ground_plane", "height_m": heights[0], "records": records}
