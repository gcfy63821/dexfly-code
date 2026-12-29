# Pretrained models

`INDEX.json` lists shipped files and byte sizes. `teacher/model.pt` is the privileged simulation teacher; `teacher/params/` contains its final training settings. `student_init/student.pt` contains student initialization weights.

The teacher was first trained with joint hand/object/contact rewards, then continued with object-only rewards. The bundled `teacher/params/hand_motion.json` describes the final continuation stage. The [current public training workflow](../training/README.md#dexx-force-training) uses a different reward schedule.

| Model | Role | Input |
| --- | --- | --- |
| `joint_prompt/seed42/student.pt`, `seed43/student.pt` | Distilled student after grasp RL continuation | 8 × 129: local feedback plus 22D joint goal |
| `mask_joint/final/student.pt` | Masked joint-goal student | Local history, joint goal and validity mask |
| `mask_tip/final/student.pt` | Masked fingertip-goal student | Local history, fingertip goal and validity mask |
| `mask_mixed/final/student.pt` | Joint/fingertip/contact combinations | Local history plus explicit modality and finger masks |
| `paired/right_seed*/student.pt`, `paired/left_seed*/student.pt` | Separate right/left actors distilled from right-hand rollouts | Checkpoint-specific 8-frame prompt interface |

The inference loader reads each checkpoint's metadata and normalization. Select the checkpoint for the intended prompt format and hand joint order. The bundled weights come from distinct research runs; benchmark results are recorded with their original experiments.
