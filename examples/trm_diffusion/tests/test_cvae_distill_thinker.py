# ABOUTME: Tests the CVAE distillation student (train.distill_cvae_posterior) on the p16 Sudoku distillation setup:
# ABOUTME: zero-init equivalence, gradient routing, per-episode eps, and z fixed per image across sampling steps.
import dataclasses
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from hydra.utils import instantiate


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from datasets.data_sample import collate_data_samples  # noqa: E402
from models.distill_thinkers import ThinkerFrozenPainterDistillACT  # noqa: E402
from test_distill_thinker import _distill_model, pytestmark  # noqa: E402, F401


DEV = torch.device("cuda")
ACC = SimpleNamespace(device=DEV, backward=lambda l: l.backward(), clip_grad_norm_=torch.nn.utils.clip_grad_norm_)


_BUILT = {}


def _cvae(posterior):
    """One fresh model per posterior for the whole module (a build takes ~50 s); the first test using it trains it."""
    if posterior not in _BUILT:
        model, cfg = _distill_model(
            [f"+train.distill_cvae_posterior={posterior}", "+train.distill_cvae_kl_weight=0.1"]
        )
        _BUILT[posterior] = model, collate_data_samples([instantiate(cfg.data.train_dataset)[i] for i in range(16)])
    return _BUILT[posterior]


@pytest.mark.parametrize("posterior", ["x0", "teacher_code"])
def test_starts_as_the_plain_student_and_trains_every_new_part(posterior):
    model, batch = _cvae(posterior)
    model.train()
    torch.manual_seed(0)
    s = model.painter._prepare_training_sample(batch, DEV)
    z = torch.randn(16, 64, device=DEV)
    with torch.no_grad():  # z_proj starts at zero: the encoding is the plain student's
        enc = model._encode_condition(dataclasses.replace(s, thinker_z=z))
        assert torch.equal(enc, ThinkerFrozenPainterDistillACT._encode_condition(model, s))
        mu, logvar = model.posterior_params({"target": model.teacher_target(s)}, s)
        assert mu.abs().max() == 0 and logvar.abs().max() == 0  # q = N(0, I) = the prior: KL 0
    with pytest.raises(ValueError):
        model._encode_condition(s)  # no z

    opt_ids = {id(p) for o in model.build_optimizers(1, 100) for g in o.optimizer.param_groups for p in g["params"]}
    new = [model.z_proj, model.posterior] + ([model.posterior_encoder] if posterior == "x0" else [])
    assert all(id(p) in opt_ids for m in new for p in m.parameters())

    frozen = {
        k: v.clone()
        for k, v in model.state_dict().items()
        if k.startswith(("teacher_", "thinker_painter_translator.", "painter."))
    }
    before = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(("z_proj.", "posterior"))}
    opts = model.build_optimizers(1, 100)
    out = [model.train_step([batch], ACC, opts, None, step)[0] for step in range(4)]
    print([(o["distill_loss"], o["cvae_kl_nats"]) for o in out])
    # warmup lr is 0 at step 0, z_proj moves from step 1, the posterior (gradient through z_proj) from step 2; the KL
    # is then ~1e-8, where float32 rounding of exp(logvar) - 1 - logvar can give either sign
    assert out[2]["cvae_kl_nats"] == 0 and out[3]["cvae_kl_nats"] != 0
    after = model.state_dict()
    assert all(torch.equal(frozen[k], after[k]) for k in frozen)
    moved = {k.split(".")[0] for k in before if not torch.equal(before[k], after[k])}
    assert moved == {"z_proj", "posterior"} | ({"posterior_encoder"} if posterior == "x0" else set()), moved


def test_eps_is_drawn_once_per_episode():
    model, batch = _cvae("teacher_code")
    model.train()
    model.halt_threshold, model.halt_exploration_prob, model._act_carry = -1e9, 0.0, None
    opts = model.build_optimizers(1, 100)
    model.train_step([batch], ACC, opts, None, 0)
    slot = model._act_carry[0]
    eps0 = slot["z_eps"].clone()
    assert not slot["halted"].any()  # threshold -1e9: no sample halts before n_sup
    model.train_step([batch], ACC, opts, None, 1)
    assert torch.equal(slot["z_eps"], eps0)


def test_sampling_keeps_one_z_per_image_for_every_step_and_the_null_pass():
    model, batch = _cvae("x0")
    model.eval()
    model.sampling_pipeline.num_inference_steps = 3
    seen = []
    orig = model.forward

    def forward(sample, *args, **kwargs):
        seen.append(sample.thinker_z.clone())
        return orig(sample, *args, **kwargs)

    model.forward = forward
    sample = model._batch_to_sample(batch, DEV)
    with torch.no_grad():
        model.sampling_pipeline.sample_one_batch(model, sample, DEV)
    assert len(seen) >= 3 and all(torch.equal(z, seen[0]) for z in seen)
    assert seen[0].shape == (16, 64) and seen[0].std() > 0.5
    [d] = model.prep_mb_data([batch], DEV)  # eval_step's validation-loss path also gets a prior z
    assert d["sample"].thinker_z.shape == (16, 64)


def _per_token():
    """The teacher-code posterior at β=0 with the per-token z decoder (as `_cvt0_zt`), built once."""
    if "per_token" not in _BUILT:
        model, cfg = _distill_model(
            [
                "+train.distill_cvae_posterior=teacher_code",
                "+train.distill_cvae_kl_weight=0",
                "+train.distill_cvae_z_decoder=per_token",
            ]
        )
        _BUILT["per_token"] = model, collate_data_samples([instantiate(cfg.data.train_dataset)[i] for i in range(16)])
    return _BUILT["per_token"]


def test_per_token_decoder_starts_plain_and_learns_token_specific_offsets():
    model, batch = _per_token()
    model.train()
    model._act_carry = None
    torch.manual_seed(0)
    s = model.painter._prepare_training_sample(batch, DEV)
    z = torch.randn(16, 64, device=DEV)
    n_tokens = model.thinker.inner.config.seq_len
    with torch.no_grad():
        assert model.z_proj(z).shape == (16, n_tokens, model.thinker.inner.config.hidden_size)
        enc = model._encode_condition(dataclasses.replace(s, thinker_z=z))
        assert torch.equal(enc, ThinkerFrozenPainterDistillACT._encode_condition(model, s))

    before = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(("z_proj.", "posterior."))}
    opts = model.build_optimizers(1, 100)
    for step in range(4):  # warmup lr 0 at step 0; the decoder's output layer moves from step 1, its MLP from step 2
        model.train_step([batch], ACC, opts, None, step)
    after = model.state_dict()
    moved = {k for k in before if not torch.equal(before[k], after[k])}
    assert {"z_proj.out.weight", "z_proj.mlp.0.weight", "z_proj.mlp.2.weight"} <= moved, moved
    with torch.no_grad():
        off = model.z_proj(z)
    assert (off - off.mean(1, keepdim=True)).abs().max() > 0  # tokens get different offsets

    model.eval()  # sampling draws a prior z per image and runs through the decoder
    sample = model._batch_to_sample(batch, DEV)
    assert sample.thinker_z.shape == (16, 64)
    with torch.no_grad():
        assert model(dataclasses.replace(s, thinker_z=sample.thinker_z)).pred.shape == s.x_noisy.shape


def test_distill_weight_zero_backprops_the_painter_loss_alone():
    model, batch = _per_token()
    model.train()
    norms = []

    def clip(params, max_norm):
        params = list(params)
        norms.append((len(params), float(torch.nn.utils.clip_grad_norm_(params, max_norm))))

    acc = SimpleNamespace(device=DEV, backward=lambda l: l.backward(), clip_grad_norm_=clip)
    opts = model.build_optimizers(1, 100)
    n_thinker = len(model.get_thinker_params())
    saved = model.painter_weight, model.distill_weight, model.painter_loss
    # a painter loss that is 0 but still depends on the logits: with distill weight 0 nothing reaches the thinker
    model.painter_weight, model.painter_loss = 1.0, lambda sample, logits: logits.float().pow(2).mean((1, 2)) * 0
    try:
        for w in (0.0, 1.0):
            model.distill_weight, model._act_carry = w, None
            norms.clear()
            losses = model.train_step([batch], acc, opts, None, 0)[0]
            thinker_norm = [n for k, n in norms if k == n_thinker][0]
            assert losses["painter_loss"] == 0 and losses["distill_loss"] > 0  # distill_loss is still logged
            assert (thinker_norm == 0) if w == 0 else (thinker_norm > 0), (w, thinker_norm)
    finally:
        model.painter_weight, model.distill_weight, model.painter_loss = saved
