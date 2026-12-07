# ABOUTME: Tests condition-stream steering of the CLEVR MM-DiT painter (translator.steer_cond / steer_image): the
# ABOUTME: thinker's object tokens steer the painter's object tokens, image steering is unchanged, gradients route.
import os
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from datasets.data_sample import DataSample  # noqa: E402
from factory import build_model  # noqa: E402
from models.interfaces import TRMOutput  # noqa: E402


DEV = torch.device("cuda")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
# clevr_thinker_cnn_cond_act as wcss_mmdit.sh builds it, with a randomly initialized painter (routing only)
BASE = [
    "experiment=clevr_thinker_mmdit_cnn",
    "painter.checkpoint=null",
    "mode=thinker_act",
    "thinker.with_halt_head=true",
    "run.wandb_project=null",
    "data.clevr_root=cache_dir",
]
N_OBJ, GRID = 10, 256


def _build(extra):
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=BASE + extra)
    cfg.eval_callbacks = None
    assert cfg.data.max_objects == N_OBJ
    return build_model(cfg, instantiate(cfg.diffusion)).to(DEV)


def _perturb_zero_init(module):
    """The output projections start at zero, which blocks gradient and hides routing; give them small values."""
    with torch.no_grad():
        for p in module.parameters():
            if p.abs().max() == 0:
                p.normal_(std=1e-2)


def _logits(model, b=4):
    return torch.randn(b, N_OBJ + GRID, model.thinker.vocab_size, device=DEV)


def _sample(model, b=4):
    d = model.painter.net.txt_embedder.in_features
    mask = torch.ones(b, N_OBJ, device=DEV)
    mask[:, 6:] = 0
    return DataSample(
        embedding_conditions=torch.randn(b, N_OBJ, d, device=DEV),
        embedding_mask=mask,
        x_noisy=torch.randn(b, *model.noise_shape, device=DEV),
        timesteps=torch.rand(b, device=DEV),
    )


def test_object_tokens_steer_the_condition_stream_and_grid_tokens_the_image_stream():
    model = _build(["translator.steer_cond=true"])
    sc = model.thinker_painter_translator.eval()
    plain = _build([]).thinker_painter_translator.eval()
    _perturb_zero_init(sc)
    assert len(sc.cond_projs) == len(sc.projs) - 1
    plain.load_state_dict({k: v for k, v in sc.state_dict().items() if not k.startswith("cond_projs.")})
    logits, t = _logits(model), torch.rand(4, device=DEV)
    with torch.no_grad():
        out = sc(TRMOutput(logits=logits), timesteps=t)
        ref = plain(TRMOutput(logits=logits), timesteps=t)
        # image residuals are exactly the plain translator's (eval-mode bridge: per-token)
        assert all(torch.equal(a, b) for a, b in zip(out.block_residuals, ref.block_residuals))
        assert ref.cond_block_residuals is None
        assert out.cond_block_residuals[0].shape[:2] == (4, N_OBJ)
        # object token 3 moves only condition token 3; a grid token moves no condition token
        moved = logits.clone()
        moved[:, 3] += 1.0
        out2 = sc(TRMOutput(logits=moved), timesteps=t)
        for a, b in zip(out.cond_block_residuals, out2.cond_block_residuals):
            changed = (a - b).abs().amax(dim=(0, 2)) > 0
            assert changed.tolist() == [i == 3 for i in range(N_OBJ)]
        assert all(torch.equal(a, b) for a, b in zip(out.block_residuals, out2.block_residuals))
        moved = logits.clone()
        moved[:, N_OBJ + 50] += 1.0
        out3 = sc(TRMOutput(logits=moved), timesteps=t)
        assert all(torch.equal(a, b) for a, b in zip(out.cond_block_residuals, out3.cond_block_residuals))


def test_condition_only_steering_routes_gradient_through_the_object_tokens_only():
    with pytest.raises(Exception, match="nothing would be steered"):  # Hydra wraps the ValueError
        _build(["translator.steer_image=false"])
    model = _build(["translator.steer_cond=true", "translator.steer_image=false"])
    tr = model.thinker_painter_translator
    assert tr.projs is None
    _perturb_zero_init(tr)
    _perturb_zero_init(model.painter.net.final_layer)  # a random-init painter's zero final layer outputs x0_hat = 0
    model.train()
    s = _sample(model)
    logits = _logits(model).requires_grad_(True)
    pred = model.run_painter(s, logits)
    with torch.no_grad():
        unsteered = model.painter(s, None).pred
    assert (pred.float() - unsteered.float()).abs().max() > 0  # the condition residuals reach the output
    pred.float().pow(2).mean().backward()
    g = logits.grad.abs().amax(dim=(0, 2))
    assert (g[:N_OBJ] > 0).all() and (g[N_OBJ:] == 0).all()
