"""
factory.py — Build models, datasets, and schedulers from a Hydra DictConfig.

Supports four training modes (set via cfg.mode in the experiment config):

  painter_base  — Standalone painter (UNetPainter / DiTPainter).
                  The full model is declared under cfg.painter with a Hydra
                  _target_; scheduler / train_cfg / eval_cfg are injected here.

  thinker_base  — ThinkerFrozenPainterBase: TRM thinker + frozen pre-trained
                  painter.  Sub-configs (thinker, painter, condition_encoder,
                  translator, loss, eval_callbacks) are separate Hydra config
                  groups wired together by build_model. Used by the sudoku/
                  CLEVR thinker experiments.

  action_thinker_base — Same wiring as thinker_base, but builds an
                  ActionThinkerFrozenPainterBase (adds predict_action() for
                  models/dp_eval_callbacks.py's closed-loop rollouts). Used by
                  the PushT/BlockPush/ToolHang thinker experiments.

  thinker_act   — Same wiring as thinker_base, but builds a
                  ThinkerFrozenPainterACT: real ACT-style persistent-carry
                  training (requires thinker.with_halt_head=true) instead of
                  the fixed-n_sup deep-supervision loop. See
                  models/painter_thinkers.py's ThinkerFrozenPainterACT
                  docstring for the full mechanics.
"""

from __future__ import annotations

from typing import Optional

from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import Dataset

from configs.schemas import (
    ClassifierLossConfig,
    EvalConfig,
    NoisySwapConfig,
    PainterStageConfig,
    ThinkerStageConfig,
    TrainConfig,
    TwoStageConfig,
)
from models.base import BaseModel
from models.action_painters import ActionThinkerFrozenPainterBase
from models.painter_thinkers import ThinkerFrozenPainterBase


# ── TrainConfig / EvalConfig builders ─────────────────────────────────────────


def _noisy_swap_cfg(cfg: DictConfig) -> Optional[NoisySwapConfig]:
    ns = cfg.train.get("noisy_swap", None)
    if ns is None:
        return None
    return NoisySwapConfig(
        prob=float(ns.get("prob", 0.0)),
        t_min=int(ns.get("t_min", 80)),
        t_max=int(ns.get("t_max", 100)),
    )


def _classifier_loss_cfg(cfg: DictConfig) -> Optional[ClassifierLossConfig]:
    cl = cfg.train.get("classifier_loss", None)
    if cl is None:
        return None
    return ClassifierLossConfig(
        weight=float(cl.get("weight", 0.0)),
        t_max=int(cl.get("t_max", 200)),
        target=str(cl.get("target", "x0_pred")),
        loss_type=str(cl.get("loss_type", "ce")),
        noisy_classifier=bool(cl.get("noisy_classifier", False)),
        classifier_path=cl.get("classifier_path", None),
    )


def _two_stage_cfg(cfg: DictConfig) -> Optional[TwoStageConfig]:
    ts = cfg.train.get("two_stage", None)
    if ts is None:
        return None
    ps = ts.get("painter", {})
    tp = ts.get("thinker", {})
    return TwoStageConfig(
        painter=PainterStageConfig(
            n_sup=int(ps.get("n_sup", -1)),
            freeze_thinker=bool(ps.get("freeze_thinker", False)),
            every=int(ps.get("every", 1)),
            H_cycles=ps.get("H_cycles", None),
            L_cycles=ps.get("L_cycles", None),
        ),
        thinker=ThinkerStageConfig(
            n_sup=int(tp.get("n_sup", -1)),
            every=int(tp.get("every", 1)),
        ),
    )


def _train_cfg(cfg: DictConfig) -> TrainConfig:
    tr = cfg.train
    return TrainConfig(
        seed=int(tr.seed),
        batch_size=int(tr.batch_size),
        num_steps=int(tr.num_steps),
        compile=bool(tr.get("compile", True)),
        gradient_accumulation_steps=int(tr.get("gradient_accumulation_steps", 1)),
        sudoku_loss_weight=float(tr.get("sudoku_loss_weight", 1.0)),
        mse_loss_weight=float(tr.get("mse_loss_weight", 1.0)),
        cfg_prob=float(tr.get("cfg_prob", 0.0)),
        force_unconditional_painter=bool(tr.get("force_unconditional_painter", False)),
        noisy_swap=_noisy_swap_cfg(cfg),
        classifier_loss=_classifier_loss_cfg(cfg),
        two_stage=_two_stage_cfg(cfg),
        noisy_dropout_p_max=float(tr.get("noisy_dropout_p_max", 0.0)),
        minsnr_gamma=float(tr["minsnr_gamma"]) if tr.get("minsnr_gamma") is not None else None,
        grad_clip=float(tr.get("grad_clip", 1.0)),
        steer_grad_clip=float(tr["steer_grad_clip"]) if tr.get("steer_grad_clip") is not None else None,
        steer_grad_t_min=float(tr["steer_grad_t_min"]) if tr.get("steer_grad_t_min") is not None else None,
        steer_grad_unweighted=bool(tr.get("steer_grad_unweighted", False)),
        translator_checkpoint=tr.get("translator_checkpoint"),
        freeze_translator=bool(tr.get("freeze_translator", False)),
        thinker_checkpoint=tr.get("thinker_checkpoint"),
        thinker_sees_x0=tr.get("thinker_sees_x0"),
        thinker_x0_prob=float(tr.get("thinker_x0_prob", 1.0)),
        thinker_x0_ramp_steps=int(tr["thinker_x0_ramp_steps"]) if tr.get("thinker_x0_ramp_steps") is not None else None,
        thinker_x0_lam=float(tr["thinker_x0_lam"]) if tr.get("thinker_x0_lam") is not None else None,
        thinker_x0_ramp_knots=[float(k) for k in tr["thinker_x0_ramp_knots"]]
        if tr.get("thinker_x0_ramp_knots") is not None else None,
        thinker_x0_lam_std=float(tr["thinker_x0_lam_std"]) if tr.get("thinker_x0_lam_std") is not None else None,
        painter_grad_clip=float(tr["painter_grad_clip"]) if tr.get("painter_grad_clip") is not None else None,
    )


def _eval_cfg(cfg: DictConfig) -> EvalConfig:
    ev = cfg.eval
    return EvalConfig(
        eval_every=int(ev.eval_every),
        save_every=int(ev.save_every),
        log_every=int(ev.log_every),
        cfg_scale=float(ev.get("cfg_scale", 1.0)),
        num_samples=int(ev.get("num_samples", 7680)),
        batch_size=int(ev.get("batch_size", 384)),
        num_ddim_steps=int(ev.get("num_ddim_steps", 20)),
        num_log_images=int(ev.get("num_log_images", 10)),
        classifier_path=ev.get("classifier_path", None),
        use_halt_head=bool(ev.get("use_halt_head", False)),
        halt_threshold=float(ev.get("halt_threshold", 0.0)),
    )


def _eval_callback_cfgs(cfg: DictConfig) -> Optional[list]:
    """eval_callbacks followed by tune_callbacks (tuning-run diagnostics)."""
    return [*(cfg.get("eval_callbacks") or []), *(cfg.get("tune_callbacks") or [])] or None


# ── Public builders ────────────────────────────────────────────────────────────


def build_datasets(cfg: DictConfig) -> tuple[Dataset, Dataset]:
    return instantiate(cfg.data.train_dataset), instantiate(cfg.data.val_dataset)


def build_model(cfg: DictConfig, scheduler) -> BaseModel:
    mode = str(cfg.mode)
    train_cfg = _train_cfg(cfg)
    eval_cfg = _eval_cfg(cfg)

    sampling = cfg.get("sampling")

    if mode == "painter_base":
        # Full model is declared under cfg.painter (or cfg.model) with _target_.
        # scheduler / train_cfg / eval_cfg / sampling_pipeline are injected here.
        model_cfg = cfg.get("model") or cfg.get("painter")
        return instantiate(
            model_cfg,
            scheduler=scheduler,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            sampling_pipeline=sampling,
        )

    if mode == "thinker_base":
        # ThinkerFrozenPainterBase is assembled from separate config groups.
        # cfg.thinker / cfg.painter / cfg.condition_encoder / cfg.translator /
        # cfg.loss / cfg.eval_callbacks are each their own Hydra config group.
        # Both thinker and painter are instantiated inside ThinkerFrozenPainterBase.
        return ThinkerFrozenPainterBase(
            thinker=cfg.thinker,
            painter=cfg.painter,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            condition_encoder=cfg.condition_encoder,
            loss=cfg.loss,
            thinker_painter_translator=cfg.translator,
            eval_callbacks=_eval_callback_cfgs(cfg),
            scheduler=scheduler,
            sampling_pipeline=sampling,
        )

    if mode == "thinker_act_gram":
        # thinker_act wiring with a GRAM stochastic thinker (thinker._target_=models.gram_thinkers.GramSpatialTRM):
        # posterior on the solved image in training, prior otherwise; loss + train.gram_beta * KL. See
        # models/gram_thinkers.py.
        from models.gram_thinkers import GramThinkerFrozenPainterACT

        return GramThinkerFrozenPainterACT(
            thinker=cfg.thinker,
            painter=cfg.painter,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            condition_encoder=cfg.condition_encoder,
            loss=cfg.loss,
            thinker_painter_translator=cfg.translator,
            eval_callbacks=_eval_callback_cfgs(cfg),
            scheduler=scheduler,
            sampling_pipeline=sampling,
            halt_threshold=float(cfg.train.get("act_halt_threshold", 0.0)),
            halt_exploration_prob=float(cfg.train.get("act_halt_exploration_prob", 0.1)),
            continue_bias_init=float(cfg.train.get("act_continue_bias_init", 1.0)),
            halt_label_margin=(
                float(cfg.train.act_halt_label_margin) if cfg.train.get("act_halt_label_margin") is not None else None
            ),
            halt_lookahead=bool(cfg.train.get("act_halt_lookahead", True)),
            halt_label_clean=bool(cfg.train.get("act_halt_label_clean", False)),
            gram_beta=float(cfg.train.gram_beta),
            gram_kl_balance=float(cfg.train.get("gram_kl_balance", 0.8)),
            gram_free_bits=float(cfg.train.get("gram_free_bits", 0.5)),
            gram_kl_target=float(cfg.train.gram_kl_target) if cfg.train.get("gram_kl_target") is not None else None,
            gram_kl_lr=float(cfg.train.get("gram_kl_lr", 0.01)),
        )

    if mode == "thinker_act_distill":
        # thinker_act wiring, trained only to reproduce a frozen teacher thinker's steering code
        # (train.distill_teacher_checkpoint: a `_seex0` run's checkpoint) — see models/distill_thinkers.py.
        from models.distill_thinkers import ThinkerFrozenPainterDistillACT

        # train.distill_cvae_posterior ("x0" / "teacher_code"): the student also reads a latent z with a
        # training-only posterior (models/cvae_distill_thinkers.py); unset: the plain distillation student.
        cls, cvae = ThinkerFrozenPainterDistillACT, {}
        if cfg.train.get("distill_cvae_posterior") is not None:
            from models.cvae_distill_thinkers import ThinkerFrozenPainterCVAEDistillACT

            cls = ThinkerFrozenPainterCVAEDistillACT
            cvae = {
                "posterior_input": str(cfg.train.distill_cvae_posterior),
                "kl_weight": float(cfg.train.distill_cvae_kl_weight),
                "z_dim": int(cfg.train.get("distill_cvae_z_dim", 64)),
                "z_decoder": str(cfg.train.get("distill_cvae_z_decoder", "global")),
                "z_token_dim": int(cfg.train.get("distill_cvae_z_token_dim", 32)),
                "kl_target": (
                    float(cfg.train.distill_cvae_kl_target)
                    if cfg.train.get("distill_cvae_kl_target") is not None
                    else None
                ),
                "kl_lr": float(cfg.train.get("distill_cvae_kl_lr", 0.01)),
                "prior": str(cfg.train.get("distill_cvae_prior", "standard")),
            }
        return cls(
            thinker=cfg.thinker,
            painter=cfg.painter,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            condition_encoder=cfg.condition_encoder,
            loss=cfg.loss,
            thinker_painter_translator=cfg.translator,
            eval_callbacks=_eval_callback_cfgs(cfg),
            scheduler=scheduler,
            sampling_pipeline=sampling,
            halt_threshold=float(cfg.train.get("act_halt_threshold", 0.0)),
            halt_exploration_prob=float(cfg.train.get("act_halt_exploration_prob", 0.1)),
            continue_bias_init=float(cfg.train.get("act_continue_bias_init", 1.0)),
            halt_label_margin=(
                float(cfg.train.act_halt_label_margin) if cfg.train.get("act_halt_label_margin") is not None else None
            ),
            halt_lookahead=bool(cfg.train.get("act_halt_lookahead", True)),
            teacher_checkpoint=str(cfg.train.distill_teacher_checkpoint),
            teacher_sees_x0=str(cfg.train.get("distill_teacher_sees_x0", "condition")),
            painter_weight=float(cfg.train.get("distill_painter_weight", 0.0)),
            distill_weight=float(cfg.train.get("distill_weight", 1.0)),
            random_halt_prob=(
                float(cfg.train.act_random_halt_prob) if cfg.train.get("act_random_halt_prob") is not None else None
            ),
            **cvae,
        )

    if mode == "thinker_act_paired":
        # thinker_act wiring; one-stage teacher/student: every sample through the same thinker as a teacher that
        # reads the clean target (train.thinker_sees_x0, painter's loss) and a student that reads the usual input
        # (train.pair_match_weight * MSE to the teacher's code). See models/paired_thinkers.py.
        from models.paired_thinkers import ThinkerFrozenPainterPairedACT

        return ThinkerFrozenPainterPairedACT(
            thinker=cfg.thinker,
            painter=cfg.painter,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            condition_encoder=cfg.condition_encoder,
            loss=cfg.loss,
            thinker_painter_translator=cfg.translator,
            eval_callbacks=_eval_callback_cfgs(cfg),
            scheduler=scheduler,
            sampling_pipeline=sampling,
            halt_threshold=float(cfg.train.get("act_halt_threshold", 0.0)),
            halt_exploration_prob=float(cfg.train.get("act_halt_exploration_prob", 0.1)),
            continue_bias_init=float(cfg.train.get("act_continue_bias_init", 1.0)),
            halt_label_margin=(
                float(cfg.train.act_halt_label_margin) if cfg.train.get("act_halt_label_margin") is not None else None
            ),
            halt_lookahead=bool(cfg.train.get("act_halt_lookahead", True)),
            match_weight=float(cfg.train.pair_match_weight),
        )

    if mode == "thinker_act_emapair":
        # thinker_act_paired with an EMA teacher as the student's target (train.pair_ema_decay); teacher and student
        # shared (train.pair_shared, default) or separate; optional student predictor (train.pair_predictor_hidden);
        # separate only: teacher commitment to the student's code (train.pair_commit_weight).
        # See models/ema_paired_thinkers.py.
        from models.ema_paired_thinkers import ThinkerFrozenPainterEmaPairedACT

        hidden = cfg.train.get("pair_predictor_hidden")
        return ThinkerFrozenPainterEmaPairedACT(
            thinker=cfg.thinker,
            painter=cfg.painter,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            condition_encoder=cfg.condition_encoder,
            loss=cfg.loss,
            thinker_painter_translator=cfg.translator,
            eval_callbacks=_eval_callback_cfgs(cfg),
            scheduler=scheduler,
            sampling_pipeline=sampling,
            halt_threshold=float(cfg.train.get("act_halt_threshold", 0.0)),
            halt_exploration_prob=float(cfg.train.get("act_halt_exploration_prob", 0.1)),
            continue_bias_init=float(cfg.train.get("act_continue_bias_init", 1.0)),
            halt_label_margin=(
                float(cfg.train.act_halt_label_margin) if cfg.train.get("act_halt_label_margin") is not None else None
            ),
            halt_lookahead=bool(cfg.train.get("act_halt_lookahead", True)),
            match_weight=float(cfg.train.pair_match_weight),
            ema_decay=float(cfg.train.get("pair_ema_decay", 0.999)),
            shared=bool(cfg.train.get("pair_shared", True)),
            predictor_hidden=int(hidden) if hidden is not None else None,
            commit_weight=float(cfg.train.get("pair_commit_weight", 0.0)),
        )

    if mode == "thinker_act":
        # Same wiring as thinker_base, but ThinkerFrozenPainterACT replaces
        # the fixed-n_sup deep-supervision loop with real ACT-style
        # persistent-carry training (requires thinker.with_halt_head=true).
        # Kept as a separate mode/class (rather than modifying thinker_base)
        # so the existing sudoku/CLEVR thinker experiments are entirely
        # untouched. act_halt_threshold/act_halt_exploration_prob/
        # act_continue_bias_init/act_halt_label_margin live under cfg.train
        # (CLI-overridable via train.act_halt_threshold=... etc.) since
        # they're specific to this training loop, not applicable to
        # thinker_base. act_halt_label_margin unset (the default) keeps the
        # halt head's original MSE regression; set it to opt into the BCE
        # classification formulation instead — see ThinkerFrozenPainterACT's
        # own docstring for why that's opt-in rather than a default switch.
        from models.painter_thinkers import ThinkerFrozenPainterACT

        return ThinkerFrozenPainterACT(
            thinker=cfg.thinker,
            painter=cfg.painter,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            condition_encoder=cfg.condition_encoder,
            loss=cfg.loss,
            thinker_painter_translator=cfg.translator,
            eval_callbacks=_eval_callback_cfgs(cfg),
            scheduler=scheduler,
            sampling_pipeline=sampling,
            halt_threshold=float(cfg.train.get("act_halt_threshold", 0.0)),
            halt_exploration_prob=float(cfg.train.get("act_halt_exploration_prob", 0.1)),
            continue_bias_init=float(cfg.train.get("act_continue_bias_init", 1.0)),
            halt_label_margin=(
                float(cfg.train.act_halt_label_margin) if cfg.train.get("act_halt_label_margin") is not None else None
            ),
            halt_lookahead=bool(cfg.train.get("act_halt_lookahead", True)),
            halt_label_clean=bool(cfg.train.get("act_halt_label_clean", False)),
        )

    if mode == "action_thinker_base":
        # Same wiring as thinker_base, but ActionThinkerFrozenPainterBase adds
        # predict_action() — the closed-loop rollout entry point
        # models/dp_eval_callbacks.py needs for the action-diffusion tasks
        # (PushT/BlockPush/ToolHang). Kept as a separate mode (rather than
        # swapping thinker_base's class outright) so the existing sudoku/CLEVR
        # thinker experiments are entirely untouched.
        return ActionThinkerFrozenPainterBase(
            thinker=cfg.thinker,
            painter=cfg.painter,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            condition_encoder=cfg.condition_encoder,
            loss=cfg.loss,
            thinker_painter_translator=cfg.translator,
            eval_callbacks=_eval_callback_cfgs(cfg),
            scheduler=scheduler,
            sampling_pipeline=sampling,
        )

    raise ValueError(
        f"Unknown mode: {mode!r}. "
        "Set cfg.mode to 'painter_base', 'thinker_base', or 'action_thinker_base' in your experiment config."
    )
