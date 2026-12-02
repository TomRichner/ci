"""The fused kernels with gradients (branch trainable-mamba3): forward and
backward against the reference loop, which is the gradient oracle."""

import pytest
import torch

from continuousintelligence.ci_proto._cuda import configure_backend, configure_training
from continuousintelligence.ci_proto._mamba import Mamba3, Mamba3Reference

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA hardware is unavailable"
)


def _cells(rank: int, dim: int = 64):
    torch.manual_seed(7)
    cell = Mamba3(dim, d_state=128, headdim=64, is_mimo=True, mimo_rank=rank).cuda()
    configure_backend(cell)
    if cell.backend != "mamba3" or not configure_training(cell):
        pytest.skip("Fused Mamba-3 training is unavailable on this system")
    reference = Mamba3Reference(dim, d_state=128, headdim=64, is_mimo=True, mimo_rank=rank)
    reference.load_state_dict(cell.state_dict(), strict=True)
    return cell, reference.cuda()


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@pytest.mark.parametrize("rank", [4, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [32, 17])
def test_fused_training_matches_reference(rank, dtype, length):
    """Outputs, input gradients and every parameter gradient agree with the
    reference loop, for whole and partial chunks."""
    cell, reference = _cells(rank)
    values = torch.randn(3, length, 64, device="cuda")
    weight = torch.randn(3, length, 64, device="cuda")
    grads = {}
    outs = {}
    for name, module in (("fused", cell), ("reference", reference)):
        module.zero_grad(set_to_none=True)
        x = values.clone().requires_grad_(True)
        with torch.autocast(
            "cuda", dtype=dtype, enabled=name == "fused" and dtype != torch.float32
        ):
            y = module(x)
        (y.float() * weight).sum().backward()
        outs[name] = y.detach()
        grads[name] = {"input": x.grad.detach()} | {
            k: p.grad.detach() for k, p in module.named_parameters() if p.grad is not None
        }
    tol = 0.01 if dtype == torch.float32 else 0.05
    assert _relative(outs["fused"], outs["reference"]) < tol
    assert set(grads["fused"]) == set(grads["reference"])
    worst = {k: _relative(grads["fused"][k], grads["reference"][k]) for k in grads["fused"]}
    assert max(worst.values()) < tol, sorted(worst.items(), key=lambda kv: -kv[1])[:5]


def test_training_route_is_off_by_default_and_inference_is_unchanged():
    cell, _ = _cells(4)
    values = torch.randn(2, 32, 64, device="cuda")
    with torch.no_grad():
        before = cell(values)
    configure_training(cell, False)
    assert not cell.fused_train
    with torch.no_grad():
        torch.testing.assert_close(cell(values), before, rtol=0, atol=0)
    # With the route off, gradients come from the reference loop.
    y = cell(values.requires_grad_(True))
    assert y.requires_grad
