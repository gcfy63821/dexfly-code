"""Initialize a bounded wrist head while retaining the learned finger policy."""

import torch


def expand_wrist_checkpoint(checkpoint, target_state):
    result = dict(checkpoint)
    state = dict(checkpoint["model_state_dict"])
    for key, target in target_state.items():
        old = state[key]
        if old.shape == target.shape:
            continue
        if (
            key.startswith("actor.fusion.")
            and old.shape[0] == 22
            and target.shape[0] == 28
            and old.shape[1:] == target.shape[1:]
        ):
            value = torch.zeros_like(target)
            value[:22] = old
            state[key] = value
        elif key in ("std", "log_std") and old.numel() == 22 and target.numel() == 28:
            value = target.clone()
            value[:22] = old
            value[22:] = 0.1 if key == "std" else torch.log(value.new_tensor(0.1))
            state[key] = value
        else:
            raise ValueError(
                f"Unexpected checkpoint shape change: {key}: {old.shape} -> {target.shape}"
            )
    result["model_state_dict"] = state
    return result
