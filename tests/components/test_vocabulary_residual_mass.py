"""Check backward acceptance when residual mass is smaller than two FP32 ULPs at one."""

import os
from pathlib import Path
import subprocess
import sys


def _exercise():
    import torch
    import triton
    from hyperflare_recipes.components import vocabulary_sampling as sampling
    from unittest.mock import patch

    @triton.jit
    def controlled_uniform(seed, lo, hi, c2, c3):
        return tl.where(lo == 0, 0.875, 0.9999999403953552)

    assert not torch.cuda.is_initialized()
    assert os.environ.get("TRITON_INTERPRET") == "1"
    target = torch.tensor([0.5 + 3 * 2.0 ** -24, 0.5 - 3 * 2.0 ** -24], dtype=torch.float32)
    proposal = torch.tensor([0.5, 0.5], dtype=torch.float32)
    mass = (target - proposal).clamp_min(0).sum()
    assert target.sum() == proposal.sum() == 1
    assert mass / ((mass + 1) - 1) == 0.75

    # Both first-step distributions are identical. The only valid correction is
    # at step two when its proposed token 1 fails the controlled acceptance draw.
    selected = torch.zeros((4, 8))
    selected[0, :2] = torch.tensor([0.5, target[1]])
    selected[1, :2] = 0.5
    selected[2, :3] = 1
    selected[3, :2] = 1
    residual = torch.zeros_like(selected)
    residual[0, :3] = torch.tensor([0., mass, 1.])
    residual[1, :3] = torch.tensor([-float("inf"), mass.log(), 0.])
    legacy = torch.zeros((3, 32))
    legacy[:, :3] = residual[:3, :3].T
    live = torch.tensor([1], dtype=torch.int32)
    zero = torch.tensor([0], dtype=torch.int64)
    valid = torch.ones(3, dtype=torch.bool)
    ids = torch.tensor([0, 1], dtype=torch.int64)
    cap = torch.tensor([3], dtype=torch.int32)
    state = (zero, zero, live, zero, live, zero, zero, zero)
    results = []
    for mode in ("priced", "plain", "compatibility"):
        length = torch.tensor([2 if mode == "priced" else 3], dtype=torch.int32)
        tokens = torch.full((3,), -2, dtype=torch.int64)
        proposed, accepted, offered = [torch.tensor([-1], dtype=torch.int32) for _ in range(3)]
        ok = torch.zeros(1, dtype=torch.bool)
        increment = torch.tensor([-1], dtype=torch.int64)
        survival = torch.full((2,), -2.)
        outputs = (tokens, proposed, accepted, offered, ok, increment, survival)
        args = dict(WIDTH=3, WORLD=1, RANK_PAD=1, CAPACITY=1, BATCH=1, VOCAB=2,
                    WORDS=32, RESERVATION=4, SURVIVAL=2, HAS_LIMITS=True, HAS_INDICES=False)
        with patch.object(sampling, "_philox_uniform_f32", controlled_uniform):
            if mode == "compatibility":
                sampling._complete_block[(1,)](selected, legacy, ids, valid, valid, length, *state, *outputs,
                                                POSITIONS=4, RUNNING=1, **args)
            else:
                sampling._verify_stage3_complete_kernel[(1,)](
                    selected, residual, ids, valid, valid, length, None, None, cap if mode == "priced" else None,
                    *state, *outputs, POS_PAD=4, PLANE=8, RUNNING_STATE=1, **args,
                )
        results.append((mode, ok.item(), tokens.tolist(), proposed.item(), accepted.item(), offered.item(),
                        increment.item(), survival.tolist()))
    assert not torch.cuda.is_initialized()
    for mode, ok, tokens, proposed, accepted, offered, increment, survival in results:
        assert ok and tokens == [0, 0, -1], results
        assert (proposed, accepted, offered, increment) == (2, 1, 1 if mode == "priced" else 2, 4)
        assert survival[0] == 1
        if mode == "priced":
            assert survival[1] == -1
        else:
            assert 0.999999 < survival[1] < 1
    print(results)


def test_small_residual_mass():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    assert os.environ.get("TRITON_INTERPRET") == "1"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    import triton.language as tl
    root = Path(__file__).resolve().parents[2]
    if (root / "hyperflare_recipes").is_dir():
        sys.path.insert(0, str(root))
    _exercise()
