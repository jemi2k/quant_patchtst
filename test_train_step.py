"""Synthetic, CPU-only checks of task losses and optimizer updates."""

import math
import unittest
from unittest.mock import patch

import torch
from torch import nn

from train_step import train_step


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.last = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))

    def forward(self, windows):
        return torch.stack((self.first * windows[:, 0, 0], self.last * windows[:, -1, 0]), dim=1)


class TinyClassifier(nn.Module):
    def __init__(self, tasks, short_weights=(1.0, -3.0)):
        super().__init__()
        self.tasks = tasks
        self.backbone = TinyBackbone()
        self.heads = nn.ModuleDict()
        for task in tasks:
            head = nn.Linear(2, 1, dtype=torch.float64)
            weights = (1.0, 1.0) if task == "long" else short_weights
            with torch.no_grad():
                head.weight.copy_(torch.tensor([weights], dtype=torch.float64))
                head.bias.fill_(-weights[0] - 2.0 * weights[1])
            self.heads[task] = head

    def forward(self, windows):
        features = self.backbone(windows)
        return torch.cat([self.heads[task](features) for task in self.tasks], dim=1)


def windows_from_ends(ends):
    windows = torch.zeros(len(ends), 96, 1, dtype=torch.float64)
    windows[:, 0, 0], windows[:, -1, 0] = torch.tensor(ends, dtype=torch.float64).T
    return windows


def snapshot(model):
    return {name: param.detach().clone() for name, param in model.named_parameters()}


class TrainStepTests(unittest.TestCase):
    learning_rate = 0.125

    def assert_update(self, model, initial, name, gradient):
        expected = initial[name] - self.learning_rate * initial[name].new_tensor(gradient)
        actual = dict(model.named_parameters())[name].detach()
        torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-8, msg=name)

    def check_two_task_update(self, short_weights, expected_shared):
        model = TinyClassifier(("long", "short"), short_weights)
        optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate)
        initial = snapshot(model)
        losses = train_step(model, optimizer, windows_from_ends([(1.0, 1.0)]),
                            torch.zeros(1, 2, dtype=torch.float64), torch.ones(1))
        for task in model.tasks:
            self.assertAlmostEqual(losses[task], math.log(2), places=7)
            self.assert_update(model, initial, f"heads.{task}.weight", [[0.5, 1.0]])
            self.assert_update(model, initial, f"heads.{task}.bias", [0.5])
        self.assertAlmostEqual(losses["total"], 2 * math.log(2), places=7)
        self.assert_update(model, initial, "backbone.first", expected_shared[0])
        self.assert_update(model, initial, "backbone.last", expected_shared[1])

    def test_conflict_projects_over_both_shared_parameters(self):
        """Raw gradients (.5,.5), (.5,-1.5); global dot = -.5."""
        self.check_two_task_update((1.0, -3.0), (1.6, -0.8))

    def test_positive_global_dot_keeps_locally_conflicting_coordinate(self):
        """Raw gradients (.5,.5), (2,-1); global dot = +.5."""
        self.check_two_task_update((4.0, -2.0), (2.5, -0.5))

    def test_zero_shared_norm_does_not_skip_own_head_update(self):
        self.check_two_task_update((0.0, 0.0), (0.5, 0.5))

    def test_independent_models_use_only_own_weighted_objective(self):
        ends = [(1.0, 2.0), (0.5, -1.0)]
        targets, weights = [1.0, 0.0], [1.0, 3.0]
        for task, head_weights in (("long", (1.0, 1.0)), ("short", (1.0, -3.0))):
            with self.subTest(task=task):
                model = TinyClassifier((task,))
                optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate)
                initial = snapshot(model)
                losses = train_step(model, optimizer, windows_from_ends(ends),
                                    torch.tensor(targets).unsqueeze(1), torch.tensor(weights))
                total_loss, bias = 0.0, 0.0
                head_grad, shared_grad = [0.0, 0.0], [0.0, 0.0]
                for (first, last), target, weight in zip(ends, targets, weights):
                    logit = (first - 1.0) * head_weights[0] + 2.0 * (last - 1.0) * head_weights[1]
                    normalized_weight = weight / sum(weights)
                    total_loss += normalized_weight * (math.log1p(math.exp(logit)) - target * logit)
                    residual = normalized_weight * (1.0 / (1.0 + math.exp(-logit)) - target)
                    bias += residual
                    head_grad[0] += residual * first
                    head_grad[1] += residual * 2.0 * last
                    shared_grad[0] += residual * head_weights[0] * first
                    shared_grad[1] += residual * head_weights[1] * last
                self.assertEqual(set(losses), {task, "total"})
                self.assertAlmostEqual(losses[task], total_loss, places=6)
                self.assertAlmostEqual(losses["total"], total_loss, places=6)
                self.assert_update(model, initial, f"heads.{task}.weight", [head_grad])
                self.assert_update(model, initial, f"heads.{task}.bias", [bias])
                self.assert_update(model, initial, "backbone.first", shared_grad[0])
                self.assert_update(model, initial, "backbone.last", shared_grad[1])

    def test_masks_and_task_weights_remove_invalid_labels_before_bce(self):
        model = TinyClassifier(("long", "short"), short_weights=(4.0, -2.0))
        optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate)
        initial = snapshot(model)
        missing = float("nan")
        labels = torch.tensor([[0.0, missing], [1.0, 0.0], [missing, 1.0]])
        weights = torch.tensor([[3.0, 2.0], [1.0, 6.0], [0.0, 2.0]])
        valid = torch.tensor([[True, False], [True, True], [True, True]])
        losses = train_step(model, optimizer, windows_from_ends([(1.0, 1.0)] * 3),
                            labels, weights, valid_mask=valid)
        for task in model.tasks:
            self.assertAlmostEqual(losses[task], math.log(2), places=7)
            self.assert_update(model, initial, f"heads.{task}.weight", [[0.25, 0.5]])
            self.assert_update(model, initial, f"heads.{task}.bias", [0.25])
        self.assert_update(model, initial, "backbone.first", 1.25)
        self.assert_update(model, initial, "backbone.last", -0.25)

    def test_inactive_head_and_optimizer_state_remain_untouched(self):
        for inactive_index, inactive in enumerate(("long", "short")):
            with self.subTest(inactive=inactive):
                model = TinyClassifier(("long", "short"))
                optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate,
                                            momentum=0.9, weight_decay=0.2)
                windows = windows_from_ends([(1.0, 1.0)])
                labels, weights = torch.zeros(1, 2), torch.ones(1)
                train_step(model, optimizer, windows, labels, weights)
                initial = snapshot(model)
                active = model.tasks[1 - inactive_index]
                saved_buffers = {param: optimizer.state[param]["momentum_buffer"].clone()
                                 for param in model.heads[inactive].parameters()}
                valid = torch.ones_like(labels, dtype=torch.bool)
                valid[:, inactive_index] = False
                labels[:, inactive_index] = float("nan")
                losses = train_step(model, optimizer, windows, labels, weights, valid_mask=valid)
                self.assertIsNone(losses[inactive])
                self.assertAlmostEqual(losses["total"], losses[active])
                self.assertFalse(torch.equal(model.heads[active].weight, initial[f"heads.{active}.weight"]))
                for name, param in model.heads[inactive].named_parameters():
                    self.assertIsNone(param.grad)
                    self.assertTrue(torch.equal(initial[f"heads.{inactive}.{name}"], param))
                    self.assertTrue(torch.equal(saved_buffers[param], optimizer.state[param]["momentum_buffer"]))

    def test_one_active_dual_head_matches_single_task_gradient(self):
        windows = windows_from_ends([(1.0, 1.0), (0.5, -1.0)])
        target = torch.tensor([[0.0], [1.0]])
        weights = torch.tensor([1.0, 3.0])
        for column, task in enumerate(("long", "short")):
            with self.subTest(task=task):
                dual = TinyClassifier(("long", "short"))
                single = TinyClassifier((task,))
                dual_labels = torch.full((2, 2), float("nan"))
                dual_labels[:, column:column + 1] = target
                valid = torch.isfinite(dual_labels)
                dual_loss = train_step(dual, torch.optim.SGD(dual.parameters(), lr=self.learning_rate),
                                       windows, dual_labels, weights, valid_mask=valid)
                single_loss = train_step(single, torch.optim.SGD(single.parameters(), lr=self.learning_rate),
                                         windows, target, weights)
                self.assertEqual(single_loss["total"], dual_loss["total"])
                dual_params = dict(dual.named_parameters())
                for name, param in single.named_parameters():
                    torch.testing.assert_close(dual_params[name], param, rtol=0, atol=0)

    def test_empty_batch_skips_optimizer_entirely(self):
        model = TinyClassifier(("long", "short"))
        optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate, momentum=0.9, weight_decay=0.2)
        windows = windows_from_ends([(1.0, 1.0)])
        train_step(model, optimizer, windows, torch.zeros(1, 2), torch.ones(1))
        initial = snapshot(model)
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            losses = train_step(model, optimizer, windows, torch.full((1, 2), float("nan")), torch.zeros(1))
            step.assert_not_called()
        for task in model.tasks:
            self.assertIsNone(losses[task])
        self.assertIsNone(losses["total"])
        for name, param in model.named_parameters():
            self.assertTrue(torch.equal(param, initial[name]))


if __name__ == "__main__":
    unittest.main()
