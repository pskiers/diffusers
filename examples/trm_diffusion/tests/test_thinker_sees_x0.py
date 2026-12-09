# ABOUTME: Tests train.thinker_sees_x0 (the thinker reads the clean target, the painter's input is unchanged): on Sudoku
# ABOUTME: it equals the dataset-level `_seex0` input; on CLEVR x0 replaces x_t; a CLEVR distill teacher matches its run.
import dataclasses
import os
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from datasets.data_sample import collate_data_samples  # noqa: E402
from eval.clevr_eval_callbacks import _scene_to_data_sample  # noqa: E402
from factory import build_model  # noqa: E402


R = "runs/local_rope_debug"
PAINTER = f"{R}/ckpt/painter_p16_all.pt"
CLEVR_ROOT = "cache_dir"
DEV = torch.device("cuda")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
needs_sudoku = pytest.mark.skipif(not os.path.exists(PAINTER), reason="needs the p16_all painter (runs/local_rope_debug)")
needs_clevr = pytest.mark.skipif(
    not os.path.exists(f"{CLEVR_ROOT}/CLEVR_v1.0/scenes"), reason="needs CLEVR in cache_dir/CLEVR_v1.0"
)
CLEVR = [
    "experiment=clevr_thinker_mmdit_cnn",
    f"data.clevr_root={CLEVR_ROOT}",
    "mode=thinker_act",
    "thinker.with_halt_head=true",
    "painter.painter_dtype=null",
    "+train.force_unconditional_painter=true",
]


def _build(overrides, painter=PAINTER):
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=overrides + [f"painter.checkpoint={painter}", "run.wandb_project=null"])
    cfg.eval_callbacks = None
    return build_model(cfg, instantiate(cfg.diffusion)).to(DEV), cfg


def _sudoku_overrides(name):
    return [l.strip() for l in open(f"{R}/{name}") if l.strip() and not l.startswith(("painter.checkpoint=", "eval"))]


def _batch(cfg, n, **ds_kwargs):
    ds = instantiate(cfg.data.val_dataset, **ds_kwargs)
    return collate_data_samples([ds[i] for i in range(n)])


@needs_gpu
@needs_sudoku
def test_sudoku_condition_mode_equals_dataset_seex0(monkeypatch):
    # TF32 convolutions (cuDNN's default) would turn the inputs' float32 rounding difference into ~1e-3 relative
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    switch, cfg = _build(_sudoku_overrides("ov_all_act.txt") + ["+train.thinker_sees_x0=condition"])
    seex0, _ = _build(_sudoku_overrides("ov_all_seex0.txt"))
    seex0.load_state_dict(switch.state_dict())
    switch.eval(), seex0.eval()
    puzzles, solved = _batch(cfg, 8), _batch(cfg, 8, condition_is_solution=True)
    assert not torch.equal(puzzles.spatial_conditions, solved.spatial_conditions)

    torch.manual_seed(0)
    [d] = switch.prep_mb_data([puzzles], DEV)
    s = d["sample"]
    assert torch.equal(s.spatial_conditions.cpu(), puzzles.spatial_conditions)  # the painter's input: the puzzle
    assert torch.allclose(s.thinker_x0.cpu(), solved.spatial_conditions, atol=1e-6)  # the thinker's: the solution
    s_seex0 = dataclasses.replace(s, spatial_conditions=solved.spatial_conditions.to(DEV), thinker_x0=None)
    with torch.no_grad():  # thinker_x0 went [0, 1] -> model range -> [0, 1]: equal up to float rounding
        enc, enc_seex0 = switch._encode_condition(s), seex0._encode_condition(s_seex0)
        assert torch.allclose(enc, enc_seex0, atol=1e-5), (enc - enc_seex0).abs().max()

        e = switch._batch_to_sample(puzzles, DEV)  # eval: raw [0, 1] images
        e_seex0 = seex0._batch_to_sample(solved, DEV)
        assert torch.equal(e.spatial_conditions, puzzles.spatial_conditions.to(DEV))
        assert torch.allclose(e.thinker_x0, e_seex0.spatial_conditions, atol=1e-6)
        e = dataclasses.replace(e, x_noisy=s.x_noisy, timesteps=s.timesteps)
        e_seex0 = dataclasses.replace(e_seex0, x_noisy=s.x_noisy, timesteps=s.timesteps)
        enc, enc_seex0 = switch._encode_condition(e), seex0._encode_condition(e_seex0)
        assert torch.allclose(enc, enc_seex0, atol=1e-5), (enc - enc_seex0).abs().max()

        null, null_seex0 = switch.null_condition_sample(e), seex0.null_condition_sample(e_seex0)
        assert null.thinker_x0.abs().max() == 0
        assert torch.equal(switch._encode_condition(null), seex0._encode_condition(null_seex0))


@needs_gpu
@needs_clevr
def test_clevr_x_noisy_mode_reads_x0_in_place_of_x_t():
    switch, cfg = _build(CLEVR + ["+train.thinker_sees_x0=x_noisy"], painter="null")
    switch.train()
    raw = _batch(cfg, 4)
    torch.manual_seed(0)
    [d] = switch.prep_mb_data([raw], DEV)
    s = d["sample"]
    assert torch.equal(s.thinker_x0, s.images) and not torch.equal(s.thinker_x0, s.x_noisy)

    enc = switch._encode_condition(s)
    keys = switch.condition_encoder.condition_keys
    direct = switch.condition_encoder(getattr(s, keys[0]), x_noisy=s.images, timesteps=s.timesteps).enc_emb
    reads_x_t = switch.condition_encoder(getattr(s, keys[0]), x_noisy=s.x_noisy, timesteps=s.timesteps).enc_emb
    assert torch.equal(enc, direct) and not torch.allclose(enc, reads_x_t)
    enc.float().pow(2).mean().backward()
    cnn_grads = [p.grad for n, p in switch.condition_encoder.named_parameters() if "latent_encoder" in n]
    assert cnn_grads and all(g is not None for g in cnn_grads) and sum(g.abs().sum() for g in cnn_grads) > 0

    e = switch._batch_to_sample(raw, DEV)  # eval: from raw pixels to the model range, as in training
    assert torch.allclose(e.thinker_x0, s.images, atol=1e-6)
    assert switch.null_condition_sample(e).thinker_x0.abs().max() == 0

    # the CLEVR eval callbacks build samples from scenes: with_target_image gives the dataset's own image
    ds = instantiate(cfg.data.val_dataset)
    cb = _scene_to_data_sample(
        ds.scenes[0], cfg.data.mode, image_dir=ds.image_dir, transform=ds.transform, with_target_image=True
    )
    item = ds[0]  # (its object tokens differ: "reduced" mode draws a random relation subset on every call)
    assert torch.equal(cb.images, item.images)
    cb = switch.with_eval_thinker_x0(collate_data_samples([cb]).to(DEV))
    assert torch.allclose(cb.thinker_x0, switch.painter.to_model_range(item.images[None].to(DEV)), atol=0)


@needs_gpu
@needs_clevr
def test_clevr_distill_teacher_matches_its_run(tmp_path):
    teacher, cfg = _build(CLEVR + ["+train.thinker_sees_x0=x_noisy"], painter="null")
    for m in teacher.modules():  # the translator bridge's statistics, as a trained teacher's
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(), m.running_var.uniform_(0.5, 2.0)
    ckpt = tmp_path / "teacher.pt"
    torch.save({"model_state": teacher.state_dict(), "ema_state": None}, ckpt)

    student, _ = _build(
        CLEVR
        + [
            "mode=thinker_act_distill",
            f"+train.distill_teacher_checkpoint={ckpt}",
            "+train.distill_teacher_sees_x0=x_noisy",
        ],
        painter="null",
    )
    student.painter.load_state_dict(teacher.painter.state_dict())
    student.train()
    torch.manual_seed(0)
    [d] = student.prep_mb_data([_batch(cfg, 4)], DEV)
    s = d["sample"]
    assert s.thinker_x0 is None  # the student reads x_t
    ts = student.teacher_sample(s)
    assert torch.equal(ts.thinker_x0, s.images)

    teacher.eval()
    with torch.no_grad():
        logits_out = []
        teacher.forward_with_carry(ts, logits_out=logits_out)
        expected = teacher.thinker_painter_translator._norm(logits_out[-1].float().transpose(1, 2)).transpose(1, 2)
    target = student.teacher_target(s)
    assert torch.allclose(target, expected, atol=1e-4), (target - expected).abs().max()


@needs_gpu
def test_sudoku_x0_to_x_t_curriculum():
    m, cfg = _build(
        [
            "experiment=mnist_thinker_mmdit_cnn",
            "painter.net.patch_size=16",
            "mode=thinker_act",
            "thinker.with_halt_head=true",
            "+train.thinker_sees_x0=x_noisy",
            "+train.thinker_x0_ramp_steps=100",
        ],
        painter="null",
    )
    assert m.painter.objective == "flow"
    m.train()
    raw = _batch(cfg, 4)
    for step, lam in ((0, 0.0), (50, 0.5), (100, 1.0), (300, 1.0)):
        m._ramp_step = step
        torch.manual_seed(0)
        [d] = m.prep_mb_data([raw], DEV)
        s = d["sample"]
        t = s.timesteps.view(-1, 1, 1, 1)
        noise = (s.x_noisy - t * s.images) / (1 - t)  # x_t = t x0 + (1 - t) noise
        level = lam * (1 - t)  # the thinker's input: the same noise at lam times x_t's level
        assert torch.allclose(s.thinker_x0, (1 - level) * s.images + level * noise, atol=1e-4), step
        if lam == 0:
            assert torch.equal(s.thinker_x0, s.images)
        if lam == 1:
            assert torch.allclose(s.thinker_x0, s.x_noisy, atol=1e-6)
        enc = m._encode_condition(s)
        direct = m.condition_encoder(s.spatial_conditions, x_noisy=s.thinker_x0, timesteps=s.timesteps).enc_emb
        assert torch.equal(enc, direct)

    m._ramp_step = None
    with pytest.raises(RuntimeError, match="does not set the global step"):
        m.prep_mb_data([raw], DEV)
    m.eval()  # eval and sampling read x_t
    assert m._sees_x0_now() is None and m._batch_to_sample(raw, DEV).thinker_x0 is None


@needs_gpu
def test_sudoku_constant_x0_lam():
    overrides = [
        "experiment=mnist_thinker_mmdit_cnn",
        "painter.net.patch_size=16",
        "mode=thinker_act",
        "thinker.with_halt_head=true",
        "+train.thinker_sees_x0=x_noisy",
        "+train.thinker_x0_lam=0.75",
    ]
    m, cfg = _build(overrides, painter="null")
    m.train()
    raw = _batch(cfg, 4)
    for step in (0, 10_000):
        m._ramp_step = step
        torch.manual_seed(0)
        [d] = m.prep_mb_data([raw], DEV)
        s = d["sample"]
        assert torch.allclose(s.thinker_x0, s.images + 0.75 * (s.x_noisy - s.images), atol=1e-6), step
    m.eval()  # eval and sampling read x_t
    assert m._sees_x0_now() is None and m._batch_to_sample(raw, DEV).thinker_x0 is None
    with pytest.raises(ValueError, match="two curricula"):
        _build(overrides + ["+train.thinker_x0_ramp_steps=100"], painter="null")


@needs_gpu
def test_sudoku_curriculum_lam_distribution():
    overrides = [
        "experiment=mnist_thinker_mmdit_cnn",
        "painter.net.patch_size=16",
        "mode=thinker_act",
        "thinker.with_halt_head=true",
        "+train.thinker_sees_x0=x_noisy",
        "+train.thinker_x0_ramp_steps=100",
        "+train.thinker_x0_lam_std=0.1",
    ]
    m, cfg = _build(overrides, painter="null")
    m.train()
    raw = _batch(cfg, 8)
    for step, mean in ((50, 0.5), (95, 0.95), (100, 1.0)):
        m._ramp_step = step
        torch.manual_seed(0)
        [d] = m.prep_mb_data([raw], DEV)
        s = d["sample"]
        dx = (s.x_noisy - s.images).flatten(1)
        lam = ((s.thinker_x0 - s.images).flatten(1) * dx).sum(1) / (dx * dx).sum(1)  # each sample's own lam
        assert lam.shape == (8,)
        assert torch.allclose(s.thinker_x0, s.images + lam.view(-1, 1, 1, 1) * (s.x_noisy - s.images), atol=1e-4)
        assert (lam >= -1e-4).all() and (lam <= 1 + 1e-4).all(), lam
        std = min(0.1, 1 - mean)
        if std > 0:
            assert lam.std() > 0.01 and (lam - mean).abs().max() < 5 * std, (step, lam)
        else:
            assert torch.allclose(s.thinker_x0, s.x_noisy, atol=1e-6)


def test_curriculum_lam_schedules():
    from types import SimpleNamespace

    from models.painter_thinkers import ThinkerFrozenPainterBase

    def lam(step, **cfg):
        return ThinkerFrozenPainterBase.x0_curriculum_lam(SimpleNamespace(train_cfg=SimpleNamespace(**cfg)), step)

    assert lam(5, thinker_x0_ramp_steps=None) is None
    assert lam(25, thinker_x0_ramp_steps=100) == 0.25 and lam(300, thinker_x0_ramp_steps=100) == 1.0
    assert lam(7, thinker_x0_lam=0.75) == 0.75
    knots = dict(thinker_x0_ramp_steps=100, thinker_x0_ramp_knots=[0.0, 0.6, 0.8, 1.0])
    for step, want in ((0, 0.0), (100 / 6, 0.3), (100 / 3, 0.6), (50, 0.7), (100, 1.0), (250, 1.0)):
        assert abs(lam(step, **knots) - want) < 1e-12, (step, lam(step, **knots))


@needs_gpu
def test_eval_at_curriculum_lam():
    m, cfg = _build(
        [
            "experiment=mnist_thinker_mmdit_cnn",
            "painter.net.patch_size=16",
            "mode=thinker_act",
            "thinker.with_halt_head=true",
        ],
        painter="null",
    )  # no thinker_sees_x0: eval_x0_lam also applies to a thinker trained on x_t (a control)
    m.eval()
    raw = _batch(cfg, 4)
    torch.manual_seed(0)
    x_t = torch.randn(4, *m.noise_shape, device=DEV)
    t = torch.full((4,), 0.3, device=DEV)
    plain = dataclasses.replace(m._batch_to_sample(raw, DEV), x_noisy=x_t, timesteps=t)
    assert plain.thinker_x0 is None and m._sees_x0_now() is None
    keys = m.condition_encoder.condition_keys
    with torch.no_grad():
        for lam in (0.0, 0.5, 1.0):
            m.eval_x0_lam = lam
            s = dataclasses.replace(m._batch_to_sample(raw, DEV), x_noisy=x_t, timesteps=t)
            x0 = m.painter.to_model_range(raw.images.to(DEV))
            assert torch.equal(s.thinker_x0, x0)
            enc = m._encode_condition(s)
            direct = m.condition_encoder(
                getattr(s, keys[0]), x_noisy=x0 + lam * (x_t - x0), timesteps=t
            ).enc_emb
            assert torch.equal(enc, direct), lam
            null = m.null_condition_sample(s)  # the CFG null branch: zeros, as in normal eval
            null_plain = m.null_condition_sample(plain)
            m.eval_x0_lam = None
            ref = m._encode_condition(null_plain)
            m.eval_x0_lam = lam
            assert torch.equal(m._encode_condition(null), ref)
        m.eval_x0_lam = None
        assert torch.equal(m._encode_condition(plain), m.condition_encoder(
            getattr(plain, keys[0]), x_noisy=x_t, timesteps=t).enc_emb)
