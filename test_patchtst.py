"""Synthetic checks of the three research models. Run: python -m unittest test_patchtst"""

import unittest

import torch

from configs import Config
from models.PatchTST import (
    LongOnlyPatchTST, Model, SampleKey, SharedDualHeadPatchTST, ShortOnlyPatchTST,
)
from train_step import train_step


CONDITIONS = (
    (SharedDualHeadPatchTST, ("long", "short")),
    (LongOnlyPatchTST, ("long",)),
    (ShortOnlyPatchTST, ("short",)),
)


class PatchTSTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_same_geometry_separate_parameters(self):
        cfg = Config()
        self.assertEqual((cfg.seq_len, cfg.patch_len, cfg.stride, cfg.d_model, cfg.n_heads,
                          cfg.d_ff, cfg.e_layers, cfg.dropout), (96, 16, 8, 128, 8, 256, 3, .1))
        self.assertIs(Model, SharedDualHeadPatchTST)
        models = [model_class(cfg) for model_class, _ in CONDITIONS]
        layout = {name: value.shape for name, value in models[0].backbone.state_dict().items()}
        storage = set()
        for model, (_, tasks) in zip(models, CONDITIONS):
            self.assertEqual({name: value.shape for name, value in model.backbone.state_dict().items()}, layout)
            self.assertEqual(model.tasks, tasks)
            self.assertEqual(tuple(model.heads), tasks)
            self.assertEqual(model.backbone.output_dim, 11 * 128)
            self.assertEqual(len(model.backbone.encoder.attn_layers), 3)
            addresses = {param.data_ptr() for param in model.parameters()}
            self.assertTrue(storage.isdisjoint(addresses))
            storage.update(addresses)

    @torch.no_grad()
    def test_named_head_columns_are_raw_logits_even_for_batch_of_one(self):
        windows = torch.randn(1, 96, 1)
        biases = {"long": 3.0, "short": -4.0}
        for model_class, tasks in CONDITIONS:
            model = model_class(Config()).eval()
            for task in tasks:
                model.heads[task].weight.zero_()
                model.heads[task].bias.fill_(biases[task])
            torch.testing.assert_close(model(windows), torch.tensor([[biases[task] for task in tasks]]))

    @torch.no_grad()
    def test_pooled_rows_keep_identity_and_match_individual_forwards(self):
        keys = tuple(SampleKey(asset, "fixed10k", index * 211 + 97) for index, asset in enumerate(
            ("NEAR", "ETH", "APT", "SOL", "LINK", "SUI", "AVAX", "ETH")))
        windows = torch.randn(len(keys), 96, 1) + torch.arange(len(keys)).view(-1, 1, 1)
        for model_class, tasks in CONDITIONS:
            model = model_class(Config()).eval()
            output = model.forward_with_keys(windows, keys)
            self.assertEqual(output.keys, keys)
            self.assertEqual(output.tasks, tasks)
            self.assertEqual(output.logits.shape, (len(keys), len(tasks)))
            separate = torch.cat([model(row) for row in windows.split(1)])
            torch.testing.assert_close(output.logits, separate, rtol=1e-5, atol=1e-6)
            self.assertEqual(model.attns, [None] * 3)
            with self.assertRaises(ValueError):
                model.forward_with_keys(windows, keys[:-1])

    @torch.no_grad()
    def test_attention_and_revin_are_local_to_each_window(self):
        model = SharedDualHeadPatchTST(Config(output_attention=True)).eval()
        windows = torch.randn(2, 96, 1)
        scores = model(windows)
        for attention in model.attns:
            self.assertEqual(attention.shape, (2, 8, 11, 11))
        shifted = windows + torch.tensor([3., -5.]).view(-1, 1, 1)
        torch.testing.assert_close(scores, model(shifted), atol=2e-6, rtol=1e-5)

    def test_rejects_misaligned_channels_and_wrong_window_length(self):
        model = SharedDualHeadPatchTST(Config())
        for shape in ((2, 96, 7), (2, 96), (2, 95, 1)):
            with self.assertRaises(ValueError):
                model(torch.zeros(shape))
        with self.assertRaises(ValueError):
            LongOnlyPatchTST(Config(enc_in=7))

    def test_optimizer_step_reaches_patch_encoder_and_only_present_heads(self):
        windows = torch.randn(4, 96, 1)
        for model_class, tasks in CONDITIONS:
            model = model_class(Config())
            optimizer = torch.optim.SGD(model.parameters(), lr=.01)
            if len(tasks) == 1:
                with self.assertRaises(ValueError):
                    train_step(model, optimizer, windows, torch.ones(4, 2), torch.ones(4))
            targets = torch.randint(2, (4, len(tasks))).float()
            representatives = [
                model.backbone.patch_embedding.value_embedding.weight,
                *(layer.attention.query_projection.weight for layer in model.backbone.encoder.attn_layers),
                *(model.heads[task].weight for task in tasks),
            ]
            initial = [param.detach().clone() for param in representatives]
            result = train_step(model, optimizer, windows, targets, torch.tensor([1., 2., 3., 4.]))
            self.assertEqual(set(result), set(tasks) | {"total"})
            for param in model.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
            for before, after in zip(initial, representatives):
                self.assertFalse(torch.equal(before, after))


if __name__ == "__main__":
    unittest.main()
