"""ActorCritic whose actor reads a point cloud through a PointNet.

RSL-RL's `ActorCritic` concatenates its observation groups into one flat vector
and runs an MLP over it. A point cloud in that vector would be 256 arbitrarily
ordered points, and an MLP over a fixed layout would have to learn that
dimension 12 and dimension 384 are the same kind of thing. So the cloud is
sliced out, encoded with a shared per-point MLP and a max-pool -- which is both
permutation invariant and indifferent to the duplicate points that fixed-width
sampling introduces when the crop returns fewer than `num_cloud_points` -- and
only the pooled latent goes into the MLP.

The cloud must be the **last** term in the policy observation group, because
`ObsGroup` concatenates terms in declaration order and that is what makes its
slice the trailing `3 * num_cloud_points` dimensions. Asserted at construction:
a silently mis-sliced observation would train to a plausible-looking curve and
be wrong, which is the failure mode this project has paid for twice already.

The critic is untouched. It is privileged by design and already has the object
pose exactly; giving it the cloud would only make it slower to fit.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.modules import ActorCritic


class PointNetEncoder(nn.Module):
    """(B, P, 3) -> (B, out_dim). Shared MLP, max pool, project."""

    def __init__(self, out_dim: int = 128, width: int = 256):
        super().__init__()
        self.point = nn.Sequential(
            nn.Linear(3, 64),
            nn.ELU(),
            nn.Linear(64, 128),
            nn.ELU(),
            nn.Linear(128, width),
            nn.ELU(),
        )
        self.project = nn.Sequential(nn.Linear(width, out_dim), nn.ELU())

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        return self.project(self.point(pc).max(dim=1).values)


class PointCloudActorCritic(ActorCritic):
    """`ActorCritic` with the trailing cloud slice of the policy group encoded."""

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        num_cloud_points: int = 256,
        cloud_latent_dim: int = 128,
        cloud_encoder_width: int = 256,
        extra_cloud_points: int = 0,
        object_encoder_init: str = "",
        **kwargs,
    ):
        # `extra_cloud_points` is a second point block after the first, encoded
        # by its own PointNet. It exists for the object-centred crop: the scene
        # cloud says where the object is and a crop around it says which way it
        # is turned, and one encoder over their concatenation would have to
        # learn that two coordinate frames are interleaved in one set.
        self._blocks = [num_cloud_points] + ([extra_cloud_points] if extra_cloud_points else [])
        cloud_dim = 3 * sum(self._blocks)
        policy_groups = obs_groups["policy"]
        total = sum(obs[g].shape[-1] for g in policy_groups)
        if cloud_dim >= total:
            raise ValueError(
                f"the cloud slice ({cloud_dim}) is the whole policy observation ({total}); "
                "num_cloud_points does not match the environment"
            )

        # Present the parent with the width the MLP will actually see, so the
        # normalizer and the first layer are built for [proprio, latent].
        shrunk = dict(obs)
        last = policy_groups[-1]
        if obs[last].shape[-1] < cloud_dim:
            raise ValueError(
                f"the last policy observation group '{last}' is "
                f"{obs[last].shape[-1]}-d, narrower than the {cloud_dim}-d cloud: "
                "the point cloud must be the final term of the final policy group"
            )
        shrunk[last] = obs[last].new_zeros(
            obs[last].shape[0],
            obs[last].shape[-1] - cloud_dim + cloud_latent_dim * len(self._blocks),
        )
        super().__init__(shrunk, obs_groups, num_actions, **kwargs)

        self.cloud_dim = cloud_dim
        self.cloud_encoders = nn.ModuleList(
            PointNetEncoder(cloud_latent_dim, cloud_encoder_width) for _ in self._blocks
        )
        print(
            f"Point-cloud encoders: {self._blocks} points -> "
            f"{len(self._blocks)} x {cloud_latent_dim}-d latent"
        )

        # Warm-start the object block from a probe trained to predict the
        # object's orientation. The task reward alone does not get there: on the
        # same cropped cloud a supervised probe reaches 1.7 degrees while the
        # policy reaches 33.5, so the information is present and accessible and
        # simply is not being extracted. This hands the extraction over rather
        # than plumbing an auxiliary loss through the RL algorithm.
        if object_encoder_init:
            if len(self.cloud_encoders) < 2:
                raise ValueError("object_encoder_init needs a second cloud block to initialise")
            state = torch.load(object_encoder_init, map_location="cpu", weights_only=False)
            missing = self.cloud_encoders[1].load_state_dict(state, strict=False)
            print(
                f"Object encoder warm-started from {object_encoder_init} "
                f"(unmatched: {len(missing.missing_keys)} target keys)"
            )

    def get_actor_obs(self, obs):
        parts = [obs[g] for g in self.obs_groups["policy"]]
        tail = parts[-1]
        flat, cloud = tail[..., : -self.cloud_dim], tail[..., -self.cloud_dim :]
        pieces, at = [flat], 0
        for n, enc in zip(self._blocks, self.cloud_encoders, strict=False):
            block = cloud[..., at : at + 3 * n].reshape(cloud.shape[0], n, 3)
            pieces.append(enc(block))
            at += 3 * n
        parts[-1] = torch.cat(pieces, dim=-1)
        return torch.cat(parts, dim=-1)
