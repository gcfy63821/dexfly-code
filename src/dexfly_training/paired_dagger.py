"""Independent left optimizer over mirrored samples from the original FIFO."""
import torch


def update_paired(right, left, symmetry, *, epochs=5, batch_size=512):
    """Run the untouched right update, then paired left batches in a forked RNG.

    Restoring the pre-right RNG inside the fork yields the same minibatch index
    sequence. Leaving the fork restores the post-right RNG used by the rollout.
    """
    pre_cpu = torch.get_rng_state()
    pre_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    right_metrics = right.train_replay(epochs=epochs, batch_size=batch_size)
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(pre_cpu)
        if devices:
            torch.cuda.set_rng_state_all(pre_cuda)
        left.student.train()
        loss_sum = 0.; visits = 0; steps = 0
        for _ in range(epochs):
            for cpu in right.replay.batches(batch_size):
                h = symmetry.mirror_obs_R_to_L(cpu['history'].to(left.device))
                target = symmetry.mirror_action_R_to_L(cpu['target'].to(left.device))
                loss = left.student.supervised_loss(h, target) if hasattr(left.student, 'supervised_loss') else (left.student(h)-target).square().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite mirrored DAgger loss')
                left.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(left.student.parameters(), 1.)
                left.optimizer.step()
                loss_sum += float(loss.detach()) * len(h); visits += len(h); steps += 1
        if not steps or steps != right_metrics['optimizer_steps']:
            raise RuntimeError('Right/left optimizer schedule diverged')
        left.updates += 1; left.optimizer_steps += steps
    return right_metrics, dict(mirrored_loss=loss_sum / visits,
                               mirrored_optimizer_steps=steps,
                               mirrored_sample_visits=visits,
                               mirrored_replay_size=right.replay.size)
