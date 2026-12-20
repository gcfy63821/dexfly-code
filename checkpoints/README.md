# Pretrained models

`INDEX.json` lists shipped files and byte sizes. `teacher/model.pt` is the privileged simulation teacher; `teacher/params/` contains its training settings. `student_init/student.pt` is an initialization checkpoint, not a trained grasp policy.

| Model | Role | Input |
| --- | --- | --- |
| `joint_prompt/seed42/student.pt`, `seed43/student.pt` | Distilled student after grasp RL continuation | 8 × 129: local feedback plus 22D joint goal |
| `mask_joint/final/student.pt` | Masked joint-goal student | Local history, joint goal and validity mask |
| `mask_tip/final/student.pt` | Masked fingertip-goal student | Local history, fingertip goal and validity mask |
| `mask_mixed/final/student.pt` | Joint/fingertip/contact combinations | Local history plus explicit modality and finger masks |
| `paired/right_seed*/student.pt`, `paired/left_seed*/student.pt` | Separate right/left actors distilled from right-hand rollouts | Checkpoint-specific 8-frame prompt interface |

The inference loader reads each checkpoint's metadata and normalization. Do not interchange prompt formats or apply right-hand joint ordering to a left-hand actor. The bundled weights are training artifacts from distinct runs; they are not a single checkpoint family trained on the newly converted public subset. Exact benchmark results belong to their original experiment records, not this package.
