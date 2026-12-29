"""Optional finite approach clearance; original wrist reference after takeover."""


def height_offset(step, switch, lift_m):
    fraction = (step / switch.clamp_min(1)).clamp(0, 1)
    return lift_m * (1 - fraction.square() * (3 - 2 * fraction))


def install_approach_clearance(cmd, switch, lift_m):
    base_update = cmd._update_command

    def update():
        base_update()
        target = cmd.robot.data.joint_pos_target[:, cmd.wrist_ids].clone()
        target[:, 2] += height_offset(cmd.time_step.float(), switch.float(), lift_m)
        cmd.robot.set_joint_position_target(target, joint_ids=cmd.wrist_ids)

    cmd._update_command = update
