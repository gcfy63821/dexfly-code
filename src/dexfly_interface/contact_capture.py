"""Object-filtered physical contact positions for explicit teacher goal labels."""
import torch

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def finger_links():
    from dexfly_interface.hoi.tasks.manager_based.sharpa_hand_local.hand_local_env_cfg import CONTACT_BODIES
    return {finger: tuple(body for body in CONTACT_BODIES if body.startswith(finger + "_"))
            for finger in FINGERS}


def configure_contact_points(cfg):
    for links in finger_links().values():
        for body in links:
            sensor = getattr(cfg.scene, f"grasp_{body}")
            sensor.track_contact_points = True
            sensor.max_contact_data_count_per_prim = 16


def measure_contact_points(env, robot, palm_body_id):
    """Force-weighted centroid of raw actual object contacts, in current palm frame."""
    from isaaclab.utils.math import quat_apply_inverse
    n = env.num_envs
    device = env.device
    palm_pos = robot.data.body_pos_w[:, palm_body_id]
    palm_quat = robot.data.body_quat_w[:, palm_body_id]
    forces, points, valid = [], [], []
    for finger, links in finger_links().items():
        force_sum = torch.zeros(n, device=device)
        weighted_pos = torch.zeros(n, 3, device=device)
        for body in links:
            sensor = env.scene[f"grasp_{body}"]
            normal, position, _, _, counts, starts = sensor.contact_physx_view.get_contact_data(
                dt=env.physics_dt)
            counts = counts.reshape(n, -1)
            starts = starts.reshape(n, -1)
            if counts.shape[1] != 1 or position.shape[-1] != 3:
                raise ValueError(f"Unexpected contact buffer for {body}")
            count = counts[:, 0].long()
            row = torch.repeat_interleave(torch.arange(n, device=device), count)
            if len(row):
                intra = torch.arange(len(row), device=device) - (count.cumsum(0) - count).repeat_interleave(count)
                indices = starts[:, 0].long().repeat_interleave(count) + intra
                weight = normal.reshape(-1).index_select(0, indices).abs()
                xyz = position.index_select(0, indices)
                force_sum.index_add_(0, row, weight)
                weighted_pos.index_add_(0, row, xyz * weight[:, None])
        observed = force_sum >= .5
        point_w = weighted_pos / force_sum.clamp_min(1e-9)[:, None]
        point_palm = quat_apply_inverse(palm_quat, point_w - palm_pos)
        forces.append(force_sum)
        points.append(torch.where(observed[:, None], point_palm, torch.zeros_like(point_palm)))
        valid.append(observed)
    return torch.stack(forces, 1), torch.stack(points, 1), torch.stack(valid, 1)
