# ABOUTME: Distillation student with a latent z (CVAE): a training-only posterior reads the clean target or the
# ABOUTME: teacher's code and picks z; at sampling z ~ N(0, I), drawn once per image and kept for every step.
import copy
import dataclasses
import math

import torch
import torch.distributed as dist
import torch.nn as nn
from datasets.data_sample import DataSample

from models.distill_thinkers import ThinkerFrozenPainterDistillACT
from models.sampling import _batch_size_of
from models.utility_models import TimestepMLP


class PosteriorHead(nn.Module):
    """(B, N, in_dim) tokens and (B,) timesteps -> Gaussian (mu, logvar), each (B, z_dim).

    Every token is projected to token_dim and the tokens are flattened in order (so where each token sits is kept),
    the timestep embedding is appended, and an MLP outputs the parameters. Its output layer starts at zero: q = N(0, I)
    = the prior (KL 0) at step 0.
    """

    def __init__(self, n_tokens: int, in_dim: int, z_dim: int, token_dim: int = 16, hidden: int = 512):
        super().__init__()
        self.n_tokens = n_tokens
        self.token_proj = nn.Linear(in_dim, token_dim)
        self.temb = TimestepMLP(sin_dim=128, out_dim=hidden)
        self.mlp = nn.Sequential(
            nn.Linear(n_tokens * token_dim + hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2 * z_dim)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tokens: torch.Tensor, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert tokens.dim() == 3 and tokens.shape[1] == self.n_tokens, tokens.shape
        h = self.token_proj(tokens.float()).flatten(1)
        mu, logvar = self.mlp(torch.cat([h, self.temb(timesteps)], dim=1)).chunk(2, dim=1)
        return mu, logvar


class PerTokenZDecoder(nn.Module):
    """(B, z_dim) -> (B, n_tokens, out_dim): one offset per token from a single z.

    An MLP maps z to a token_dim code for every token (its own output units per token, so each token reads z
    differently), and a Linear shared across tokens maps each code to out_dim. That Linear starts at zero: all offsets
    are 0 at step 0.
    """

    def __init__(self, z_dim: int, n_tokens: int, out_dim: int, token_dim: int = 32, hidden: int = 512):
        super().__init__()
        self.n_tokens, self.token_dim = n_tokens, token_dim
        self.mlp = nn.Sequential(nn.Linear(z_dim, hidden), nn.SiLU(), nn.Linear(hidden, n_tokens * token_dim))
        self.out = nn.Linear(token_dim, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(z).view(z.shape[0], self.n_tokens, self.token_dim))


class ThinkerFrozenPainterCVAEDistillACT(ThinkerFrozenPainterDistillACT):
    """ThinkerFrozenPainterDistillACT whose student also reads a latent z ∈ R^z_dim.

    The teacher's code depends on the specific x0 (e.g. the CLEVR layout), which the student cannot infer from the
    prompt and a high-noise x_t, so a deterministic student regresses to the average code over x0s. Here z can carry
    that choice: z_proj(z) is added to the student's condition encoding (zero-init, so the student starts as the
    plain distillation student). In training z = mu + sigma * eps from a posterior q(z | input, t), eps
    drawn once per ACT episode, with loss distill + kl_weight * KL(q || N(0, I)) (KL in nats per sample, summed over
    z's dimensions). In eval z ~ N(0, I) once per image (with_eval_thinker_x0), the same for every denoising step and
    for the CFG null pass.

    posterior_input: "x0" (a fresh copy of the student's condition encoder reading the clean target as the teacher
        does, teacher_sees_x0) or "teacher_code" (the teacher's bridged code, the distillation target). Both also read
        the sample's timestep.
    z_decoder: "global" (z_proj = one Linear: the same offset on every token) or "per_token" (PerTokenZDecoder with
        token_dim z_token_dim: each token gets its own offset from the same z).
    kl_target: a KL budget in nats per sample. kl_weight is then only beta's starting value: after every train_step
        log beta += kl_lr * (KL - kl_target) / kl_target (the step's mean KL, averaged over processes), so the
        posterior carries about kl_target nats. None: beta = kl_weight throughout.
    prior: "standard" (N(0, I)) or "learned" (p(z | student encoding, t): a PosteriorHead reading the student's own
        condition encoding before z is added, zero-init so it starts as N(0, I)). The loss's KL is KL(q || p). In
        eval sample.thinker_z is the prior's noise eps ~ N(0, I), drawn once per image: z = mu_p + sigma_p * eps,
        recomputed at every denoising step from that step's encoding (for the standard prior z = eps).
    """

    def __init__(
        self,
        *args,
        posterior_input: str,
        kl_weight: float,
        z_dim: int = 64,
        z_decoder: str = "global",
        z_token_dim: int = 32,
        kl_target: float | None = None,
        kl_lr: float = 0.01,
        prior: str = "standard",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if posterior_input not in ("x0", "teacher_code"):
            raise ValueError(f"posterior_input must be 'x0' or 'teacher_code', got {posterior_input!r}")
        self.posterior_input = posterior_input
        self.kl_weight = kl_weight
        self.z_dim = z_dim
        cfg = self.thinker.inner.config
        if z_decoder == "global":
            self.z_proj = nn.Linear(z_dim, cfg.hidden_size)
            nn.init.zeros_(self.z_proj.weight)
            nn.init.zeros_(self.z_proj.bias)
        elif z_decoder == "per_token":
            self.z_proj = PerTokenZDecoder(z_dim, cfg.seq_len, cfg.hidden_size, token_dim=z_token_dim)
        else:
            raise ValueError(f"z_decoder must be 'global' or 'per_token', got {z_decoder!r}")
        self.z_decoder = z_decoder
        if posterior_input == "x0":
            self.posterior_encoder = copy.deepcopy(self.condition_encoder)
            in_dim = cfg.hidden_size
        else:
            in_dim = self.thinker.vocab_size
        self.posterior = PosteriorHead(cfg.seq_len, in_dim, z_dim)
        if prior not in ("standard", "learned"):
            raise ValueError(f"prior must be 'standard' or 'learned', got {prior!r}")
        self.prior = prior
        if prior == "learned":
            self.prior_head = PosteriorHead(cfg.seq_len, cfg.hidden_size, z_dim)
        self.kl_target, self.kl_lr = kl_target, kl_lr
        if kl_target is not None:
            if kl_weight <= 0:
                raise ValueError("kl_target needs kl_weight > 0: it is beta's starting value")
            self.register_buffer("log_beta", torch.tensor(math.log(kl_weight)))
        self._kl_sum, self._kl_n = 0.0, 0

    def get_encoder_params(self) -> list:
        """The student's condition encoder, z_proj, the posterior (with its encoder for posterior_input=x0) and the
        learned prior's head."""
        extra = [self.z_proj, self.posterior] + ([self.posterior_encoder] if self.posterior_input == "x0" else [])
        extra += [self.prior_head] if self.prior == "learned" else []
        return super().get_encoder_params() + [p for m in extra for p in m.parameters()]

    def _encode_condition(self, sample: DataSample) -> torch.Tensor:
        """The student's encoding plus the offset of z = mu_p + sigma_p * sample.thinker_z (the prior's noise)."""
        enc = super()._encode_condition(sample)
        if sample.thinker_z is None:
            raise ValueError("the CVAE student needs sample.thinker_z (with_eval_thinker_x0, _prepare_sample)")
        assert sample.thinker_z.shape == (enc.shape[0], self.z_dim), sample.thinker_z.shape
        z = sample.thinker_z.float()
        if self.prior == "learned":
            mu_p, logvar_p = self.prior_head(enc, sample.timesteps)
            z = mu_p + (0.5 * logvar_p).exp() * z
        return self._add_z(enc, z)

    def _add_z(self, enc: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """enc (B, N, hidden) plus the z decoder's offset for z (B, z_dim)."""
        offset = self.z_proj(z)
        if self.z_decoder == "global":
            offset = offset.unsqueeze(1)
        assert offset.shape[1:] in ((1, enc.shape[2]), enc.shape[1:]), (offset.shape, enc.shape)
        return enc + offset.to(enc.dtype)

    def _with_prior_z(self, sample: DataSample) -> DataSample:
        """sample with thinker_z = the prior's noise eps ~ N(0, I) per image."""
        z = torch.randn(_batch_size_of(sample), self.z_dim, device=next(self.z_proj.parameters()).device)
        return dataclasses.replace(sample, thinker_z=z)

    def with_eval_thinker_x0(self, sample: DataSample) -> DataSample:
        """The parent's eval sample (sampling) plus the prior's noise per image."""
        return self._with_prior_z(super().with_eval_thinker_x0(sample))

    def _prepare_sample(self, mb: DataSample, device: torch.device) -> DataSample:
        """The parent's prepared sample (eval_step's validation loss) plus the prior's noise per image."""
        return self._with_prior_z(super()._prepare_sample(mb, device))

    def posterior_params(self, slot: dict, sample: DataSample) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, z_dim) mu and logvar of q(z | posterior input, t) for the slot's samples."""
        if self.posterior_input == "x0":
            tokens = self._encode_with(self.posterior_encoder, self.teacher_sample(sample), self.teacher_sees_x0)
        else:
            tokens = slot["target"]
        return self.posterior(tokens, sample.timesteps)

    def student_step(self, slot: dict, sample: DataSample):
        """The parent's step with z from the posterior; extra loss = beta * KL(q || prior)."""
        bsz = slot["z_H"].shape[0]
        fresh_eps = torch.randn(bsz, self.z_dim, device=slot["z_H"].device)
        new_episode = (slot["steps"] == 0).view(-1, 1)
        slot["z_eps"] = fresh_eps if "z_eps" not in slot else torch.where(new_episode, fresh_eps, slot["z_eps"])
        mu, logvar = self.posterior_params(slot, sample)
        z = mu + (0.5 * logvar).exp() * slot["z_eps"]
        if self.prior == "learned":
            enc = super()._encode_condition(sample)
            mu_p, logvar_p = self.prior_head(enc, sample.timesteps)
            kl = 0.5 * (logvar_p - logvar + (logvar.exp() + (mu - mu_p).pow(2)) / logvar_p.exp() - 1).sum(1)
            logits, z_H, z_L = self.thinker.reasoning_step(
                self._add_z(enc, z), slot["z_H"], slot["z_L"], sample.puzzle_id, timesteps=sample.timesteps
            )
            distill = self.distill_loss(logits, slot["target"])
        else:
            kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(1)
            logits, z_H, z_L, distill, extra = super().student_step(slot, dataclasses.replace(sample, thinker_z=z))
            assert extra is None
        self._kl_sum += kl.mean().item()
        self._kl_n += 1
        beta = self.log_beta.exp() if self.kl_target is not None else self.kl_weight
        return logits, z_H, z_L, distill, beta * kl

    def update_beta(self, kl_nats: float) -> None:
        """One dual-ascent step of log beta toward the KL budget, from this step's mean KL over all processes."""
        kl = torch.tensor(kl_nats, device=self.log_beta.device)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(kl)
            kl /= dist.get_world_size()
        self.log_beta += self.kl_lr * (kl - self.kl_target) / self.kl_target

    def train_step(self, *args, **kwargs):
        losses, lr, global_step = super().train_step(*args, **kwargs)
        losses["cvae_kl_nats"] = self._kl_sum / self._kl_n
        self._kl_sum, self._kl_n = 0.0, 0
        if self.kl_target is not None:
            losses["cvae_beta"] = self.log_beta.exp().item()
            self.update_beta(losses["cvae_kl_nats"])
        return losses, lr, global_step
