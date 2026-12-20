"""Side and joint-order handling shared by pose-reference loaders.

Missing metadata on legacy unnamed 22D arrays means right (historical format).
Named arrays infer their actual side; no loader mirrors poses or changes signs.
"""

from ..robots.constants import hand_joint_names


def normalized_names(names):
    return [n.decode() if isinstance(n, bytes) else str(n) for n in names]


def resolve_hand_side(record=None, joint_names=None, default="right"):
    record = record or {}
    sides = []
    for field in ("hand_side", "side"):
        value = record.get(field)
        if value is not None:
            if value not in ("left", "right"):
                raise ValueError(f"{field} must be left or right, got {value!r}")
            sides.append(value)
    for names in (joint_names, record.get("joint_names")):
        if names is None:
            continue
        names = normalized_names(names)
        matches = [
            side
            for side in ("left", "right")
            if len(names) == 22
            and len(set(names)) == 22
            and set(names) == set(hand_joint_names(side))
        ]
        if len(matches) != 1:
            raise ValueError(
                "Joint names must describe exactly one complete left or right Sharpa hand"
            )
        sides.append(matches[0])
    if len(set(sides)) > 1:
        raise ValueError("Conflicting hand side metadata and joint names")
    side = sides[0] if sides else default
    if side not in ("left", "right"):
        raise ValueError(f"Invalid hand side: {side!r}")
    return side


def joint_order(record, names=None):
    if names is None:
        names = record.get("joint_names")
    side = resolve_hand_side(record, names)
    canonical = hand_joint_names(side)
    order = (
        list(range(22)) if names is None else [normalized_names(names).index(n) for n in canonical]
    )
    return side, order


def with_array_side(record, data):
    """Merge an optional scalar NPZ side tag without masking a disagreement."""
    result = dict(record)
    if "hand_side" in data:
        value = data["hand_side"].item()
        if isinstance(value, bytes):
            value = value.decode()
        side = resolve_hand_side({"hand_side": value})
        if any(result.get(k) is not None for k in ("hand_side", "side", "joint_names")):
            require_side(side, resolve_hand_side(result))
        result["hand_side"] = side
    return result


def require_side(side, expected_side):
    if expected_side is not None:
        if expected_side not in ("left", "right"):
            raise ValueError("expected_side must be left or right")
        if side != expected_side:
            raise ValueError(f"Reference hand side {side} does not match expected {expected_side}")
