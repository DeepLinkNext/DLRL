"""Small deterministic objective and gradient regression tests."""

import os
import unittest

import torch
from torch.nn import functional as F

from native.algorithms import dapo_groups, dpo_terms, online_loss_sums, outcome_advantages, policy_terms

DEVICE = os.environ.get("DLRL_TEST_DEVICE", "cpu")
if DEVICE == "npu":
    import torch_npu


class Objectives(unittest.TestCase):
    def variants(self):
        rewards = torch.tensor([[0, 1, 0], [1, 1, 1]], device=DEVICE, dtype=torch.float32)
        mask = torch.tensor([[[1, 0], [1, 1], [1, 1]], [[1, 1], [1, 0], [1, 1]]],
                            device=DEVICE, dtype=torch.bool)
        return rewards, mask

    def test_group_advantages(self):
        rewards, mask = self.variants()
        centered = rewards - rewards.mean(dim=1, keepdim=True)
        grpo = outcome_advantages(rewards, mask, "grpo")
        expected = torch.stack([torch.full_like(mask[i], 1, dtype=torch.float32)
                                * (centered[i] / (rewards[i].std() + 1e-6))[:, None]
                                for i in range(len(rewards))])
        torch.testing.assert_close(grpo, expected * mask)
        torch.testing.assert_close(outcome_advantages(rewards, mask, "dapo"), grpo)
        torch.testing.assert_close(dapo_groups(rewards), torch.tensor([True, False], device=DEVICE))
        values = centered.unsqueeze(-1).expand_as(mask)[mask]
        expected = (values - values.mean()) / (values.var() + 1e-8).sqrt()
        torch.testing.assert_close(outcome_advantages(rewards, mask, "reinforce++")[mask], expected)

    def test_global_normalization_and_dual_clip(self):
        values = torch.tensor([[0.25, -1.2], [2.0, 3.0]], device=DEVICE, requires_grad=True)
        old = torch.zeros_like(values, requires_grad=True)
        adv = torch.tensor([[1., 1.], [-1., 0.]], device=DEVICE)
        mask = torch.tensor([[True, True], [True, False]], device=DEVICE)
        loss = policy_terms(values, old, adv, mask, clip_high=0.28)
        baseline = torch.stack((torch.full_like(values[0, 0], -1.28), -values[0, 1].exp(),
                                torch.full_like(values[1, 0], 3.0)))
        for token_mean in (True, False):
            total, count = online_loss_sums(loss, mask, token_mean=token_mean)
            target = baseline.mean() if token_mean else (baseline[:2].mean() + baseline[2]) / 2
            torch.testing.assert_close(total / count, target)
            expected_grad = torch.autograd.grad(target, values, retain_graph=True)[0]
            # Averaged gradients of two ranks with uneven token counts equal the global gradient.
            sums = [online_loss_sums(loss[i:i + 1], mask[i:i + 1], token_mean=token_mean)[0] for i in range(2)]
            ranks = [torch.autograd.grad(num * 2 / count, values, retain_graph=True)[0] for num in sums]
            torch.testing.assert_close((ranks[0] + ranks[1]) / 2, expected_grad)
        self.assertIsNone(torch.autograd.grad(loss.sum(), old, allow_unused=True)[0])

    def test_dpo_loss_and_reference_gradient(self):
        chosen = torch.tensor([-3., -4.], device=DEVICE, requires_grad=True)
        rejected = torch.tensor([-5., -5.], device=DEVICE, requires_grad=True)
        ref = torch.tensor([-4., -5.], device=DEVICE, requires_grad=True)
        result = dpo_terms(chosen, rejected, ref, ref, beta=0.05)
        with torch.no_grad():
            expected = F.softplus(-0.05 * (chosen - rejected))
        torch.testing.assert_close(result, expected)
        result.mean().backward()
        self.assertIsNone(ref.grad)
        self.assertTrue(bool((chosen.grad < 0).all() and (rejected.grad > 0).all()))


if __name__ == "__main__":
    unittest.main()
