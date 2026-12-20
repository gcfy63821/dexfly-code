"""Full-hand object contact and independent object/support contact instrumentation."""

import torch


def configure_support_sensor(cfg):
    from isaaclab.sensors import ContactSensorCfg

    support = cfg.scene.plate.prim_path
    # Object rigid body reports target-filtered support forces; table support is
    # never inferred from hand forces or proximity to a reference height.
    cfg.scene.button_object_support = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        history_length=3,
        max_contact_data_count_per_prim=64,
        filter_prim_paths_expr=[support],
    )
    return support


def read_contacts(env):
    from ..tasks.manager_based.sharpa_hand_local.hand_local_env_cfg import CONTACT_BODIES

    forces = []
    for body in CONTACT_BODIES:
        matrix = env.scene["grasp_" + body].data.force_matrix_w
        if matrix is None:
            raise RuntimeError(f"Missing object-filtered sensor for {body}")
        forces.append(matrix[:, 0, 0, :])
    matrix = env.scene["button_object_support"].data.force_matrix_w
    if matrix is None:
        raise RuntimeError("Missing object/support filtered force matrix")
    return torch.stack(forces, 1), matrix[:, 0].sum(1)


def read_support_contact(env):
    """PhysX object/Plate contact count; independent of object weight and hand force."""
    sensor = env.scene["button_object_support"]
    *_, counts, starts = sensor.contact_physx_view.get_contact_data(dt=env.physics_dt)
    return counts.reshape(env.num_envs, -1).sum(-1) > 0
