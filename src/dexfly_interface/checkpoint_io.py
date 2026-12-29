"""Prompt names stored in the first release's student checkpoints."""

_PROMPTS = {
    "s1_masked_joint": "joint",
    "s3_masked_tip": "fingertip",
    "s4_temporal_joint": "temporal_joint",
    "s5_masked_temporal_joint": "masked_temporal_joint",
    "s6_contact_state": "contact_state",
    "s7_contact_position": "contact_position",
    "s8_temporal_contact": "temporal_contact",
    "u0_single": "single",
    "u1_mixed": "combined",
}


def prompt_name(name):
    return _PROMPTS.get(name, name)
