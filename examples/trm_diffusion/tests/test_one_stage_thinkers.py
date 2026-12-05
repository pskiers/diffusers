# ABOUTME: Tests the one-stage teacher/student thinkers on the conditional p16 Sudoku painter: _mix (a per-episode
# ABOUTME: fraction of samples reads the solution), _pair (gradient routing of the matching loss) and GRAM's KL budget.
import math
import os
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from datasets.data_sample import collate_data_samples  # noqa: E402
from factory import build_model  # noqa: E402
from models.gram_thinkers import _LossPlusKL  # noqa: E402


PAINTER = "runs/local_rope_debug/ckpt/painter_p16.pt"
DEV = torch.device("cuda")
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.path.exists(PAINTER)), reason="needs a GPU and the p16 painter"
)
# mnist_thinker_p16_cond_act_tn2_tx0 as wcss_mmdit.sh builds it, painter in fp32
BASE = [
    "experiment=mnist_thinker_mmdit_cnn",
    "painter.net.patch_size=16",
    "mode=thinker_act",
    "thinker.with_halt_head=true",
    "translator.input_noise_std=2",
    "+train.thinker_sees_x0=condition",
    "painter.steer_from_block=1",
    "painter.steer_to_block=null",
    "translator.num_blocks=7",
    "translator.painter_grid=9",
    "translator.hidden_dim=384",
    "translator.with_timestep_emb=true",
    "painter.label_drop_rate=0.0",
    "painter.painter_dtype=null",
]


def _build(extra):
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=BASE + extra + [f"painter.checkpoint={PAINTER}", "run.wandb_project=null"])
    cfg.eval_callbacks = None
    model = build_model(cfg, instantiate(cfg.diffusion)).to(DEV)
    raw = collate_data_samples([instantiate(cfg.data.val_dataset)[i] for i in range(16)])
    return model, raw


def test_mix_reads_the_solution_for_a_fraction_of_samples_in_training_only():
    model, raw = _build(["+train.thinker_x0_prob=0.5"])
    model.train()
    torch.manual_seed(0)
    [d] = model.prep_mb_data([raw], DEV)
    s = d["sample"]
    solved = model.painter.decode_for_eval(s.images)
    is_solved = [torch.equal(s.thinker_x0[i], solved[i]) for i in range(16)]
    is_puzzle = [torch.equal(s.thinker_x0[i], s.spatial_conditions[i]) for i in range(16)]
    assert all(a != b for a, b in zip(is_solved, is_puzzle))  # each sample reads exactly one of the two
    assert 0 < sum(is_solved) < 16
    assert torch.equal(s.spatial_conditions.cpu(), raw.spatial_conditions)  # the painter keeps the puzzle

    model.eval()  # eval: every sample reads the puzzle
    [d] = model.prep_mb_data([raw], DEV)
    e = d["sample"]
    assert e.thinker_x0 is None
    with torch.no_grad():
        assert torch.equal(model._encode_condition(e), model._encode_with(model.condition_encoder, e, None))
    assert model.with_eval_thinker_x0(model._batch_to_sample(raw, DEV)).thinker_x0 is None


def test_pair_matching_loss_trains_only_the_student_pass():
    model, raw = _build(["mode=thinker_act_paired", "+train.pair_match_weight=0.03"])
    model.train()
    torch.manual_seed(0)
    [d] = model.prep_mb_data([raw], DEV)
    s = d["sample"]
    z = (d["z_H"], d["z_L"])
    tr = list(model.thinker_painter_translator.parameters())
    th = list(model.thinker.parameters())

    painter_loss, _, match, _, _, _ = model.pair_step(s, z, z)
    match.mean().backward()
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in tr)  # no route into the translator / bridge
    assert sum(p.grad.abs().sum() for p in th if p.grad is not None) > 0

    # the translator's output layers start at zero, which blocks the painter's gradient to the thinker at step 0
    zero_init = [p for p in tr if p.abs().max() == 0]
    assert zero_init
    with torch.no_grad():
        for p in zero_init:
            p.normal_(std=1e-2)
    model.zero_grad()
    painter_loss, _, match, _, _, _ = model.pair_step(s, z, z)
    painter_loss.backward()  # the teacher's painter loss trains the translator and the thinker
    assert sum(p.grad.abs().sum() for p in tr if p.grad is not None) > 0
    assert sum(p.grad.abs().sum() for p in th if p.grad is not None) > 0

    model.eval()  # eval reads the puzzle
    with torch.no_grad():
        assert torch.equal(model._encode_condition(s), model._encode_with(model.condition_encoder, s, None))
        assert not torch.allclose(model._encode_condition(s), model._encode_with(model.condition_encoder, s, "condition"))


def test_gram_kl_budget_moves_beta_toward_the_target():
    class _Thinker:
        def __init__(self, kl):
            self.kl, self._kl_terms = kl, ()

        def kl_loss(self, balance, free_bits, per_channel=True):
            assert not per_channel  # the budget is in nats per token
            return torch.full((4,), self.kl), {"gram_kl_nats_per_token": self.kl}

    inner = lambda noise_pred, logits, sample: (torch.tensor(0.0), {})  # noqa: E731
    loss_fn = _LossPlusKL(inner, beta=0.01, balance=0.8, free_bits=0.5, kl_target=2.2, kl_lr=0.01)
    assert "log_beta" in loss_fn.state_dict()
    for kl, rises in ((40.0, True), (0.5, False), (0.0, False)):  # KL is exactly 0 at init
        object.__setattr__(loss_fn, "thinker", _Thinker(kl))
        before = loss_fn.log_beta.item()
        loss, stats = loss_fn(None, None, None)
        assert math.isclose(loss.item(), math.exp(before) * kl, rel_tol=1e-5)  # this step's loss uses the old beta
        assert math.isclose(loss_fn.log_beta.item() - before, 0.01 * (kl - 2.2) / 2.2, rel_tol=1e-4)
        assert (loss_fn.log_beta.item() > before) == rises


def _grad_sum(params):
    return sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)


def _ema_pair(extra):
    model, raw = _build(["mode=thinker_act_emapair", "+train.pair_match_weight=1"] + extra)
    model.train()
    for p in model.thinker_painter_translator.parameters():  # past step 0: the zero-init output layers block gradient
        if p.abs().max() == 0:
            with torch.no_grad():
                p.normal_(std=1e-2)
    torch.manual_seed(0)
    [d] = model.prep_mb_data([raw], DEV)
    s = d["sample"]
    z = lambda th: tuple(x.to(DEV) for x in th.get_initial_states(16))  # noqa: E731
    return model, s, z


def test_emapair_separate_routes_each_loss_to_its_own_network():
    model, s, z = _ema_pair(["+train.pair_shared=false"])
    student = list(model.thinker.parameters()) + list(model.condition_encoder.parameters())
    teacher = list(model.teacher_thinker.parameters()) + list(model.teacher_encoder.parameters())
    translator = list(model.thinker_painter_translator.parameters())

    painter_loss, _, match, *_ = model.pair_step(s, z(model.teacher_thinker), z(model.thinker), z(model.ema_thinker))
    match.mean().backward()
    assert _grad_sum(student) > 0 and _grad_sum(teacher) == 0 and _grad_sum(translator) == 0
    model.zero_grad()
    painter_loss, _, match, *_ = model.pair_step(s, z(model.teacher_thinker), z(model.thinker), z(model.ema_thinker))
    painter_loss.backward()
    assert _grad_sum(teacher) > 0 and _grad_sum(translator) > 0 and _grad_sum(student) == 0
    assert all(p.grad is None for p in list(model.ema_thinker.parameters()) + list(model.ema_encoder.parameters()))

    # every trainable parameter sits in exactly one optimizer; the EMA teacher in none
    ids = [id(p) for o in model.build_optimizers(1, 100) for g in o.optimizer.param_groups for p in g["params"]]
    halt = {id(p) for th in (model.thinker, model.teacher_thinker) for p in th.halt_head.parameters()}
    trainable = {id(p) for p in model.parameters() if p.requires_grad and id(p) not in halt}
    trainable -= {id(p) for p in model.painter.parameters()}
    assert len(ids) == len(set(ids)) and set(ids) == trainable


def test_emapair_update_moves_the_target_by_one_minus_decay():
    model, s, z = _ema_pair(["+train.pair_shared=false"])
    with torch.no_grad():
        for p in model.teacher_thinker.parameters():
            p.add_(1.0)
    gap = [(pt - pe).clone() for pt, pe in zip(model.teacher_thinker.parameters(), model.ema_thinker.parameters())]
    before = [pe.clone() for pe in model.ema_thinker.parameters()]
    model.update_ema()
    for g, b, pe in zip(gap, before, model.ema_thinker.parameters()):
        assert torch.allclose(pe - b, (1 - 0.999) * g, atol=1e-6)


def test_emapair_shared_predictor_and_null_steering():
    model, s, z = _ema_pair(["+train.pair_predictor_hidden=32"])
    assert not hasattr(model, "teacher_thinker")
    x = torch.randn(4, 81, model.thinker.vocab_size, device=DEV)
    assert torch.equal(model.predictor(x), x)  # starts as the identity
    with torch.no_grad():
        model.predictor.down.weight.normal_()
    assert model.predictor(torch.zeros_like(x)).abs().max() == 0  # zero logits (null steering) stay zero
    _, _, match, *_ = model.pair_step(s, z(model.thinker), z(model.thinker), z(model.ema_thinker))
    match.mean().backward()
    assert _grad_sum(model.predictor.parameters()) > 0 and _grad_sum(model.thinker.parameters()) > 0
    assert _grad_sum(model.thinker_painter_translator.parameters()) == 0


def test_emapair_commitment_trains_only_the_teacher():
    model, s, z = _ema_pair(["+train.pair_shared=false", "+train.pair_commit_weight=0.1"])
    assert model.commit_weight == 0.1
    student = list(model.thinker.parameters()) + list(model.condition_encoder.parameters())
    teacher = list(model.teacher_thinker.parameters()) + list(model.teacher_encoder.parameters())
    *_, commit = model.pair_step(s, z(model.teacher_thinker), z(model.thinker), z(model.ema_thinker))
    assert commit.shape == (16,) and commit.mean() > 0
    commit.mean().backward()
    assert _grad_sum(teacher) > 0 and _grad_sum(student) == 0
    assert _grad_sum(model.thinker_painter_translator.parameters()) == 0  # bridge affine detached
    with pytest.raises(ValueError):
        _build(["mode=thinker_act_emapair", "+train.pair_match_weight=1", "+train.pair_commit_weight=0.1"])
