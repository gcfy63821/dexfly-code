"""PPO config for the hand-local task. Same family as the repo's other tasks."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class HandLocalPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32

    # Env-count throughput on this machine (24.5 GB card, 99 references,
    # `replicate_physics=False` because the envs hold different objects):
    #
    #     envs   steps/s   iter time   peak mem
    #      396     9,104      1.39 s     4.4 GB
    #     1024    18,758      1.75 s     5.0 GB
    #     2048    28,246      2.32 s     5.9 GB
    #     4096    38,199      3.43 s     7.7 GB
    #
    # 97% of an iteration is simulation and the sim is GPU-parallel, so env count
    # buys samples almost free: 10x the envs costs 2.5x the iteration time and
    # 1.7x the memory for 4.2x the throughput. Earlier runs used 256-396 envs,
    # which was not a memory limit -- it was never measured. At 396 envs and 99
    # references each reference saw 128 samples per iteration; at 4096 it sees
    # 1,324.
    max_iterations = 2000
    save_interval = 200
    experiment_name = "sharpa_hand_local"
    empirical_normalization = True
    # v0.5 §2.4's starting point: a small MLP, not a sequence model yet.
    policy = RslRlPpoActorCriticCfg(
        # The action is NORMALISED: [-1, 1] maps onto each joint's travel, so
        # the noise is in units of half-travel, not radians. 0.2 is ~0.17 rad on
        # the long flexion joints and ~0.07 rad on the narrow abduction ones --
        # scaled per joint, which a single radian value could not be.
        #
        # History, because both previous values were picked in the old units:
        # 0.6 rad was 44% of the average joint's full travel and larger than the
        # 0.639 rad the whole reference uses (tracking cannot beat the noise:
        # 0.35 rad error after 500 iterations vs 0.081 for playback). 0.08 rad
        # then tracked worse but touched more (lift 1.8 -> 3.1 mm), i.e. a
        # different local optimum, still 100x short of the 32.96 cm playback.
        init_noise_std=0.2,
        # Widened from [256, 256, 128] after scaling the reference set.
        # Measured at 99 references, 4096 envs, 1500 iterations (196M samples,
        # 7x the budget the 18-reference run had), per episode from frame 0:
        #
        #   references   >=80%    mean lift   finger error
        #           18   18/18        98%       0.166 rad
        #           99   87/99        89%       0.221 rad
        #
        # Not undertraining -- the larger run had the larger budget. Whether it
        # is capacity is what widening tests; if the wide net does not recover
        # the 12 points, the limit is elsewhere and the extra parameters are
        # waste.
        actor_hidden_dims=[512, 512, 256],
        critic_hidden_dims=[512, 512, 256],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # Kept small: at 5e-3 the entropy bonus was actively paying the policy
        # to hold a std it needed to shrink.
        entropy_coef=1.0e-3,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
