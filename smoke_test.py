"""Run one synthetic optimizer step per model: python smoke_test.py"""

import math

import torch

from configs import Config
from models.PatchTST import LongOnlyPatchTST, SharedDualHeadPatchTST, ShortOnlyPatchTST
from train_step import train_step


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    windows = torch.randn(4, cfg.seq_len, 1, device=device)
    labels = torch.randint(2, (4, 2), device=device).float()
    weights = torch.rand(4, device=device)
    task_names = ("long", "short")
    for model_class in (SharedDualHeadPatchTST, LongOnlyPatchTST, ShortOnlyPatchTST):
        model = model_class(cfg).to(device)
        targets = labels[:, [task_names.index(task) for task in model.tasks]]
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = train_step(model, optimizer, windows, targets, weights)
        assert all(math.isfinite(loss) for loss in losses.values()), losses
        assert all(torch.isfinite(param).all() for param in model.parameters())
        print(f"{model_class.__name__} ({device}): {losses}")


if __name__ == "__main__":
    main()
