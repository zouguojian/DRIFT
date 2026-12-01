"""Small CPU check for output contract and both global attention branches."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "field_builder"))
from model.daily import DailyDayEncoder


def main() -> None:
    torch.manual_seed(42)
    model = DailyDayEncoder(nodes=5, d_model=16, heads=4, dropout=0,
                            adjacency=torch.eye(5))
    x = torch.randn(2, 24, 5, 3)
    x[..., 1] = torch.arange(24).view(1, 24, 1)
    model.train()
    embedding, prediction = model.predict_last(x)
    assert embedding.shape == (2, 5, 16)
    assert prediction.shape == (2, 5)
    assert torch.isfinite(embedding).all() and torch.isfinite(prediction).all()
    loss = prediction.square().mean()
    loss.backward()
    for name in ("local_temporal.0.weight",
                 "global_temporal_attention.qfc.weight",
                 "global_spatial_attention.in_proj_weight"):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    model.eval()
    with torch.no_grad():
        before = model(x)
        changed = x.clone()
        changed[:, :, 4, 0] += 2
        after = model(changed)
    assert (after[:, 0] - before[:, 0]).abs().max() > 1e-8, "non-neighbor global influence absent"
    print("smoke OK: shapes, finite outputs, local/global gradients, cross-node influence")


if __name__ == "__main__":
    main()
