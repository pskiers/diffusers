from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# ── Training loop sub-configs ──────────────────────────────────────────────────


@dataclass
class NoisySwapConfig:
    prob: float = 0.0
    t_min: int = 80
    t_max: int = 100


@dataclass
class ClassifierLossConfig:
    weight: float = 0.0
    t_max: int = 200
    target: str = "x0_pred"
    loss_type: str = "ce"
    noisy_classifier: bool = False
    classifier_path: Optional[str] = None


@dataclass
class PainterStageConfig:
    n_sup: int = -1  # -1 = use model.n_sup
    freeze_thinker: bool = False
    every: int = 1
    H_cycles: Optional[int] = None
    L_cycles: Optional[int] = None


@dataclass
class ThinkerStageConfig:
    n_sup: int = -1  # -1 = use model.n_sup
    every: int = 1


@dataclass
class TwoStageConfig:
    painter: PainterStageConfig = field(default_factory=PainterStageConfig)
    thinker: ThinkerStageConfig = field(default_factory=ThinkerStageConfig)


@dataclass
class TrainConfig:
    seed: int
    batch_size: int
    num_steps: int
    compile: bool = True
    gradient_accumulation_steps: int = 1
    sudoku_loss_weight: float = 1.0
    mse_loss_weight: float = 1.0
    cfg_prob: float = 0.0
    # Thinker-frozen-painter models only: always feed the frozen painter its
    # own null_condition_sample() instead of the real sample (translator/steering
    # still sees the real one). Forces the steering pathway to supply all
    # conditioning itself, rather than nudging an already-conditional painter.
    force_unconditional_painter: bool = False
    noisy_swap: Optional[NoisySwapConfig] = None
    classifier_loss: Optional[ClassifierLossConfig] = None
    two_stage: Optional[TwoStageConfig] = None
    # Noisy channel dropout: zeroes the x_t input to the V1 encoder with probability
    # p(t) = noisy_dropout_p_max * (1 - t/T).  Highest dropout at t=0 (clean, shortcut
    # regime), zero dropout at t=T (pure noise, x_t uninformative anyway).
    noisy_dropout_p_max: float = 0.0
    # Min-SNR loss weighting (Hang et al. 2023).  When set, per-sample MSE is multiplied
    # by min(SNR(t), gamma)/SNR(t) for x0-prediction or min(SNR(t), gamma) for
    # epsilon-prediction, upweighting high-noise steps relative to easy low-noise ones.
    minsnr_gamma: Optional[float] = None
    # clip_grad_norm_ max_norm. train_steps backprop the true mean loss over
    # the effective batch, so gradients don't depend on how it is split into
    # micro-batches or GPUs. Runs from before that had gradients 1/batch_size
    # smaller: configs/train/*.yaml's grad_clip = batch_size reproduces them.
    grad_clip: float = 1.0
    # Thinker-frozen-painter models only: clip each sample's gradient reaching
    # the thinker's output through the painter to steer_grad_clip x the
    # micro-batch's median per-sample norm (None = off), so a few samples
    # (e.g. the noisiest timesteps) cannot dominate the thinker's update.
    steer_grad_clip: Optional[float] = None
    # Thinker-frozen-painter models only: samples with timestep below this give
    # no gradient to the thinker through the painter (None = off); steering and
    # the translator's training are unchanged.
    steer_grad_t_min: Optional[float] = None
    # Thinker-frozen-painter models only: the thinker's gradient through the painter
    # undoes the per-sample loss weight (e.g. painter.loss_weighting=v), so the
    # translator trains on the weighted loss and the thinker on the plain one.
    steer_grad_unweighted: bool = False
    # Thinker-frozen-painter models only: load the translator from this file (a
    # translator state_dict, e.g. one trained on the true solution) and, with
    # freeze_translator, keep it fixed so only the thinker side trains.
    translator_checkpoint: Optional[str] = None
    freeze_translator: bool = False
    # Thinker-frozen-painter models only: load the thinker and condition encoder
    # from this full thinker-stage checkpoint (painter and translator are not).
    thinker_checkpoint: Optional[str] = None
    # Thinker-frozen-painter models only: the thinker's condition encoder reads the clean
    # target (a privileged teacher view; the painter's input is unchanged). "condition": the
    # target in [0, 1] in place of the condition image (Sudoku); "x_noisy": the target in the
    # painter's model range in place of x_t (CLEVR). None = off.
    thinker_sees_x0: Optional[str] = None
    # With thinker_sees_x0: the fraction of training samples (fixed per ACT episode) that read the
    # clean target; the others read their usual input. Below 1, eval and sampling use the usual input.
    thinker_x0_prob: float = 1.0
    # With thinker_sees_x0 "x_noisy" (flow painter): a curriculum from x0 to x_t. The thinker reads
    # x0 + lam * (x_t - x0), i.e. x_t's own noise at lam times its level, lam = min(1, step / this),
    # fixed per ACT episode; eval and sampling read x_t. None = off.
    thinker_x0_ramp_steps: Optional[int] = None
    # The same input at this constant lam throughout (not with thinker_x0_ramp_steps). None = off.
    thinker_x0_lam: Optional[float] = None
    # With thinker_x0_ramp_steps: the ramp's shape, lam at equally spaced fractions 0 .. 1 of the ramp
    # (non-decreasing, ending at 1), linear in between. None = linear from 0 to 1.
    thinker_x0_ramp_knots: Optional[list[float]] = None
    # With a curriculum: each sample (per ACT episode) draws its own lam ~ N(the schedule's lam, std^2),
    # std = min(this, 1 - the schedule's lam) so it shrinks to 0 as lam reaches 1, clipped to [0, 1]. None = off.
    thinker_x0_lam_std: Optional[float] = None
    # Thinker stage with a trainable painter (joint training): clip the painter's gradient norm to this,
    # apart from the thinker's and the encoder's (the painter stage's own train.grad_clip). None = unclipped.
    painter_grad_clip: Optional[float] = None


@dataclass
class EvalConfig:
    eval_every: int
    save_every: int
    log_every: int
    cfg_scale: float = 1.0
    num_samples: int = 7680
    batch_size: int = 384
    num_ddim_steps: int = 20
    num_log_images: int = 10
    classifier_path: Optional[str] = None
    # Adaptive-halting head (see SpatialTRM.with_halt_head) — default source
    # for ThinkerFrozenPainterBase.forward()'s use_halt_head/halt_threshold
    # when a call site doesn't override them explicitly. No effect unless the
    # thinker was built with with_halt_head=True.
    use_halt_head: bool = False
    halt_threshold: float = 0.0


# ── Optimizer configs ──────────────────────────────────────────────────────────


@dataclass
class PuzzleEmbOptimConfig:
    lr: float
    weight_decay: float
    warmup_steps: int
    lr_min_ratio: float = 0.0


@dataclass
class ThinkerOptimConfig:
    lr: float
    weight_decay: float
    beta1: float
    beta2: float
    warmup_steps: int
    lr_min_ratio: float = 0.0
    puzzle_emb: Optional[PuzzleEmbOptimConfig] = None
    # "adam_atan2" (default), "adamw", or "sgd" (momentum = beta1; weight_decay is then the
    # coupled L2 coefficient: per-step decay ~ lr x weight_decay / (1 - beta1))
    optimizer: str = "adam_atan2"
    # adamw only. Thinker sqrt(v) can sit near 1e-8 (true-mean loss), where this damps the step
    eps: float = 1e-8


@dataclass
class PainterOptimConfig:
    lr: float
    weight_decay: float
    warmup_steps: int
    lr_min_ratio: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    use_adam_atan2: bool = False  # AdamATan2 instead of AdamW — see trm_wrappers.py
    # AdamW eps. Configs set 1e-8 * train.batch_size where it reproduces runs
    # from before train_steps backpropped the true mean loss (gradients were
    # 1/batch_size smaller then); see TrainConfig.grad_clip.
    eps: float = 1e-8


# ── Latent DiT configs ────────────────────────────────────────────────────────


@dataclass
class LatentDiTConfig:
    vae_checkpoint: str  # path to trained VAE .pt checkpoint
    latent_channels: int = 4
    latent_size: int = 36  # spatial size after VAE encoding (painter_size // 4)
    patch_size: int = 4  # patch_size=4 on 36×36 → 81 patches (one per cell)
    num_attention_heads: int = 8
    attention_head_dim: int = 64
    num_layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    vocab_size: int = 11  # 0=null, 1=blank, 2-10=digits 1-9
    cond_embed_dim: int = 256
    cell_size: int = 16
    painter_size: int = 144


@dataclass
class LatentDiTOptimConfig:
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 1000
    lr_min_ratio: float = 0.1


# ── Model architecture configs ─────────────────────────────────────────────────


@dataclass
class ImageEncoderConfig:
    enc_channels: int = 32
    enc_hidden_channels: tuple = field(default_factory=lambda: (16, 32))
    thinker_out_channels: Optional[int] = None  # if set and != vocab_size, adds logit_expand


@dataclass
class TimestepCondConfig:
    enc_timestep_cond: bool = False
    thinker_timestep_cond: bool = False
    decoder_timestep_cond: bool = False
    temb_dim: int = 256


@dataclass
class PainterConfig:
    vocab_size: int = 11
    painter_size: int = 144
    cell_size: int = 16
    bridge_channels: int = 16
    painter_channels: tuple = field(default_factory=lambda: (32, 64, 64))
    painter_layers_per_block: int = 2
    painter_dtype: Optional[str] = None


@dataclass
class PainterThinkerConfig:
    painter_size: int = 144
    cell_size: int = 16
    bridge_channels: int = 16
    painter_channels: tuple = field(default_factory=lambda: (32, 64, 128))
    painter_layers_per_block: int = 1
    diff_thinker_weight: float = 1.0
    thinker_bridge_mode: str = "logits"
    painter_dtype: Optional[str] = None
    # If set, TRM operates on a thinker_grid_size×thinker_grid_size grid instead of
    # painter_size//cell_size.  Encoder output is adaptively pooled to this size.
    thinker_grid_size: Optional[int] = None


# ── CLEVR DiT configs ─────────────────────────────────────────────────────────


@dataclass
class ClevrDiTConfig:
    # VAE: use a pretrained public VAE (no local checkpoint path needed)
    vae_model_name: str = "stabilityai/sd-vae-ft-mse"
    latent_channels: int = 4
    latent_size: int = 32   # 256 / 8 (8× downsampling by the VAE)
    patch_size: int = 2     # 32/2 → 16×16 = 256 patches
    num_attention_heads: int = 12
    attention_head_dim: int = 64  # inner_dim = 12*64 = 768
    num_layers: int = 12
    dropout: float = 0.0
    object_feat_dim: int = 55     # raw dim per object slot (21=absolute, 55=relative/reduced)
    max_objects: int = 10         # MAX_OBJECTS from clevr_dataset.py
    cond_embed_dim: int = 768     # must equal inner_dim; no extra projection in DiT
    image_size: int = 256


@dataclass
class ClevrDiTOptimConfig:
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 2000
    lr_min_ratio: float = 0.1


@dataclass
class ClevrPainterThinkerConfig:
    """Config for CLEVR frozen-DiT + TRM thinker training."""
    diff_thinker_weight: float = 1.0
    painter_dtype: Optional[str] = "bfloat16"
    # latent_encoder used only by V1 (encodes noisy latent into image tokens)
    latent_encoder_grid_size: int = 4   # V1: CNN encodes latent to G×G tokens; seq_len += G²
    # caption_projection delayed unfreeze: keep lr=0 for this many steps before allowing
    # caption_projection to train.  Set to a large value (e.g. 999999) to keep it frozen
    # for the entire run (Option A); set to 0 for immediate training (no delay).
    caption_proj_freeze_steps: int = 0


@dataclass
class ThinkerModelConfig:
    vocab_size: int
    seq_len: int
    hidden_size: int
    n_heads: int
    L_layers: int
    L_cycles: int
    H_cycles: int
    n_sup: int
    batch_size: int
    forward_dtype: str
    expansion: float = 4.0
    pos_encodings: str = "rope"
    mlp_t: bool = False
    puzzle_emb_ndim: int = 0
    puzzle_emb_len: int = 16
    num_puzzle_identifiers: int = 1
    halt_exploration_prob: float = 0.0
    freeze_weights: bool = False
    with_timestep_emb: bool = False
