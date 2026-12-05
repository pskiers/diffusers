# ABOUTME: One-stage teacher/student thinker with an EMA teacher as the student's target: the teacher reads the clean
# ABOUTME: target (painter's loss), the student reads the puzzle and matches the EMA teacher; weights shared or separate.
import copy
from typing import Optional

import torch
import torch.nn as nn
from datasets.data_sample import DataSample

from models.optim_utils import all_reduce_grads, apply_lr_and_step
from models.painter_thinkers import ThinkerFrozenPainterBase, _masked_merge_sample
from models.paired_thinkers import ThinkerFrozenPainterPairedACT


class LogitPredictor(nn.Module):
    """Per-token residual MLP on the student's logits (BYOL's predictor): x + W2 gelu(W1 x), bias-free so that zero
    logits (null steering) stay zero; W2 starts at zero, so it starts as the identity."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(nn.functional.gelu(self.up(x.float()))).to(x.dtype)


class ThinkerFrozenPainterEmaPairedACT(ThinkerFrozenPainterPairedACT):
    """ThinkerFrozenPainterPairedACT whose student matches an EMA copy of the teacher instead of the live teacher.

    Per sample and ACT step, on the same (x_t, t): the online teacher reads the clean target (train_cfg.
    thinker_sees_x0) and gets the painter's loss; the EMA teacher (decay ema_decay, updated after every optimizer
    step, no gradient) reads the same and its bridged code is the target; the student reads the usual input and gets
    match_weight * the per-cell MSE between its bridged code (after the predictor, if any) and that target. All three
    keep their own ACT states for the sample and halt together on the student's halt head (labels from its matching
    loss). Eval and sampling: the student, through the predictor, into the translator.

    shared: teacher and student are the same condition encoder and thinker (the student's gradient still moves the
        teacher; the EMA target and the predictor are what BYOL uses against collapse). Otherwise the teacher is a
        separate encoder + thinker (same architecture and initial weights as the student, its own thinker
        optimizer) that only the painter's loss trains.
    predictor_hidden: hidden width of a LogitPredictor on the student's logits; None = no predictor.
    commit_weight: separate teacher only: adds commit_weight * the per-cell MSE between the teacher's bridged code
        and the student's (student side detached) to the teacher's loss, so the teacher pays for code the student
        cannot reproduce (as VQ-VAE's commitment loss, or the prior-side KL of a VAE). 0 = off.
    """

    def __init__(
        self,
        *args,
        ema_decay: float = 0.999,
        shared: bool = True,
        predictor_hidden: Optional[int] = None,
        commit_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if commit_weight > 0 and shared:
            raise ValueError("commit_weight needs separate teacher and student weights (shared=False)")
        self.ema_decay, self.shared, self.commit_weight = ema_decay, shared, commit_weight
        if not shared:
            self.teacher_encoder = copy.deepcopy(self.condition_encoder)
            self.teacher_thinker = copy.deepcopy(self.thinker)
        enc, th = self._teacher_modules()
        self.ema_encoder, self.ema_thinker = copy.deepcopy(enc), copy.deepcopy(th)
        for m in (self.ema_encoder, self.ema_thinker):
            m.requires_grad_(False)
        self.predictor = None
        if predictor_hidden is not None:
            self.predictor = LogitPredictor(self.thinker.vocab_size, predictor_hidden)

    def _teacher_modules(self) -> tuple:
        if self.shared:
            return self.condition_encoder, self.thinker
        return self.teacher_encoder, self.teacher_thinker

    def train(self, mode: bool = True):
        """The EMA teacher always runs in eval mode."""
        super().train(mode)
        self.ema_encoder.eval()
        self.ema_thinker.eval()
        return self

    # ── Parameter groups: a separate teacher thinker gets its own thinker optimizer ──
    def get_encoder_params(self) -> list:
        teacher_thinker_ids = set() if self.shared else {id(p) for p in self.teacher_thinker.parameters()}
        return [p for p in super().get_encoder_params() if id(p) not in teacher_thinker_ids]

    def build_optimizers(self, world_size, num_steps) -> list:
        optims = super().build_optimizers(world_size, num_steps)
        if not self.shared:
            optims = optims + self.teacher_thinker.build_optimizers(world_size, num_steps)
        return optims

    def run_painter(self, sample: DataSample, logits: torch.Tensor) -> torch.Tensor:
        """The student's steering (eval, sampling): through the predictor, if any, into the translator."""
        if self.predictor is not None:
            logits = self.predictor(logits)
        return super().run_painter(sample, logits)

    @torch.no_grad()
    def update_ema(self):
        """EMA teacher <- decay * EMA teacher + (1 - decay) * online teacher; buffers copied."""
        for ema_m, m in zip((self.ema_encoder, self.ema_thinker), self._teacher_modules()):
            for pe, p in zip(ema_m.parameters(), m.parameters()):
                pe.lerp_(p.detach(), 1.0 - self.ema_decay)
            for be, b in zip(ema_m.buffers(), m.buffers()):
                be.copy_(b)

    def pair_step(self, sample: DataSample, z_T: tuple, z_S: tuple, z_E: tuple):
        """One reasoning step of the online teacher, the student and the EMA teacher on the same sample.

        Returns (painter loss, its loss dict, (B,) matching loss, (B,) painter loss per sample, new teacher,
        student and EMA teacher (z_H, z_L), (B,) commitment loss: teacher code vs the detached student code).
        """
        b = sample.x_noisy.shape[0]
        mode = self.train_cfg.thinker_sees_x0
        enc_T, th_T = self._teacher_modules()
        e_T = self._encode_with(enc_T, sample, mode)
        e_S = self._encode_condition(sample)
        t = sample.timesteps
        if self.shared:
            pid = None if sample.puzzle_id is None else torch.cat([sample.puzzle_id] * 2)
            logits, z_H, z_L = self.thinker.reasoning_step(
                torch.cat([e_T, e_S]), torch.cat([z_T[0], z_S[0]]), torch.cat([z_T[1], z_S[1]]), pid,
                timesteps=torch.cat([t, t]),
            )
            logits_T, logits_S = logits[:b], logits[b:]
            z_T, z_S = (z_H[:b], z_L[:b]), (z_H[b:], z_L[b:])
        else:
            logits_T, *z_T = th_T.reasoning_step(e_T, z_T[0], z_T[1], sample.puzzle_id, timesteps=t)
            logits_S, *z_S = self.thinker.reasoning_step(e_S, z_S[0], z_S[1], sample.puzzle_id, timesteps=t)
        with torch.no_grad():
            logits_E, *z_E = self.ema_thinker.reasoning_step(
                self._encode_with(self.ema_encoder, sample, mode), z_E[0], z_E[1], sample.puzzle_id, timesteps=t
            )
        scale_fn = getattr(self.loss_fn, "scale_logits_for_painter", None)
        noise_pred = ThinkerFrozenPainterBase.run_painter(
            self, sample, scale_fn(logits_T) if scale_fn is not None else logits_T
        )
        painter_loss, loss_dict = self.loss_fn(noise_pred, logits_T, sample)
        per_sample_painter = (noise_pred.float() - sample.target.float()).pow(2).flatten(1).mean(1).detach()
        student = self.predictor(logits_S) if self.predictor is not None else logits_S
        match = (self.bridge(student) - self.bridge(logits_E)).pow(2).flatten(1).mean(1)
        commit = (self.bridge(logits_T) - self.bridge(student).detach()).pow(2).flatten(1).mean(1)
        return painter_loss, loss_dict, match, per_sample_painter, tuple(z_T), tuple(z_S), tuple(z_E), commit

    def _initial(self, thinker, bsz: int, device) -> tuple:
        return tuple(z.to(device) for z in thinker.get_initial_states(bsz))

    def train_step(self, micro_batches, accelerator, optimizers, ema, global_step, **kwargs):
        """ThinkerFrozenPainterPairedACT.train_step with a third (EMA teacher) carry and the EMA update."""
        device = accelerator.device
        K = len(micro_batches)
        n_sup = self.n_sup
        _, th_T = self._teacher_modules()
        views = (("z_T", th_T), ("z_S", self.thinker), ("z_E", self.ema_thinker))

        if self._act_carry is None:
            self._act_carry = []
            for mb in micro_batches:
                sample = self._prepare_sample(mb, device)
                bsz = sample.x_noisy.shape[0]
                slot = {name: self._initial(th, bsz, device) for name, th in views}
                z_H0_init = slot["z_S"][0][:, 0].detach().clone()
                slot.update(
                    {
                        "sample": sample,
                        "steps": torch.zeros(bsz, dtype=torch.long, device=device),
                        "halted": None,
                        "pending_halt": torch.zeros(bsz, dtype=torch.bool, device=device),
                        "z_prev": z_H0_init.clone(),
                        "z_init": z_H0_init.clone(),
                        "hist_z": [[] for _ in range(bsz)],
                        "hist_loss": [[] for _ in range(bsz)],
                    }
                )
                self._act_carry.append(slot)

        totals: dict[str, float] = {}
        completed_histories: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for i, slot in enumerate(self._act_carry):
            prev_halted = slot["halted"]
            if prev_halted is not None and prev_halted.any():
                fresh = self._prepare_sample(micro_batches[i], device)
                bsz = fresh.x_noisy.shape[0]
                slot["sample"] = _masked_merge_sample(slot["sample"], fresh, prev_halted)
                m = prev_halted.view(-1, 1, 1)
                for name, th in views:
                    f_H, f_L = self._initial(th, bsz, device)
                    slot[name] = (torch.where(m, f_H, slot[name][0]), torch.where(m, f_L, slot[name][1]))
                slot["steps"] = torch.where(prev_halted, torch.zeros_like(slot["steps"]), slot["steps"])
                slot["pending_halt"] = slot["pending_halt"] & ~prev_halted
                m2 = prev_halted.view(-1, 1)
                fresh_z_H0 = self._initial(self.thinker, bsz, device)[0][:, 0].detach()
                slot["z_prev"] = torch.where(m2, fresh_z_H0, slot["z_prev"])
                slot["z_init"] = torch.where(m2, fresh_z_H0, slot["z_init"])
                for j in prev_halted.nonzero(as_tuple=True)[0].tolist():
                    slot["hist_z"][j] = []
                    slot["hist_loss"][j] = []

            painter_loss, loss_dict, match, per_sample_painter, slot["z_T"], slot["z_S"], slot["z_E"], commit = (
                self.pair_step(slot["sample"], slot["z_T"], slot["z_S"], slot["z_E"])
            )
            loss = painter_loss + self.match_weight * match.mean()
            if self.commit_weight > 0:
                loss = loss + self.commit_weight * commit.mean()
            accelerator.backward(loss / K)
            for k, v in {**loss_dict, "match_loss": match.mean().item(), "commit_loss": commit.mean().item(),
                         "teacher_painter_loss": per_sample_painter.mean().item()}.items():
                totals[k] = totals.get(k, 0.0) + v
            slot["steps"] = slot["steps"] + 1

            z_H0 = slot["z_S"][0][:, 0].detach()
            match_detached = match.detach()
            for j in range(z_H0.shape[0]):
                slot["hist_z"][j].append(z_H0[j])
                slot["hist_loss"][j].append(match_detached[j])

            pred = self.thinker.predict_halt_value(slot["z_S"][0], slot["z_prev"])
            slot["z_prev"] = z_H0
            is_last_step = slot["steps"] >= n_sup
            head_wants_halt = pred <= self.halt_threshold
            halted = is_last_step | (slot["pending_halt"] if self.halt_lookahead else head_wants_halt)
            if self.halt_exploration_prob > 0 and n_sup > 1:
                b = halted.shape[0]
                explore = torch.rand(b, device=device) < self.halt_exploration_prob
                min_steps = torch.where(
                    explore,
                    torch.randint(2, n_sup + 1, (b,), device=device),
                    torch.zeros(b, dtype=torch.long, device=device),
                )
                halted = halted & (slot["steps"] >= min_steps)
            slot["pending_halt"] = head_wants_halt & ~halted & self.halt_lookahead
            slot["halted"] = halted
            for j in halted.nonzero(as_tuple=True)[0].tolist():
                completed_histories.append(
                    (slot["z_init"][j], torch.stack(slot["hist_z"][j]), torch.stack(slot["hist_loss"][j]))
                )

        enc_params = self.get_encoder_params()
        teacher_thinker_params = [] if self.shared else list(self.teacher_thinker.parameters())
        all_reduce_grads(self.get_thinker_params() + teacher_thinker_params + enc_params + self.get_painter_params())
        accelerator.clip_grad_norm_(self.get_thinker_params(), self.train_cfg.grad_clip)
        if teacher_thinker_params:
            accelerator.clip_grad_norm_(teacher_thinker_params, self.train_cfg.grad_clip)
        if enc_params:
            accelerator.clip_grad_norm_(enc_params, self.train_cfg.grad_clip)
        lr = apply_lr_and_step(optimizers, global_step)
        global_step += 1
        self.update_ema()
        if ema is not None:
            ema.update(self)

        losses = {k: v / K for k, v in totals.items()}
        halt_loss = self.thinker.train_halt_head_ragged(completed_histories, label_margin=self.halt_label_margin)
        if completed_histories:
            losses["halt_head_loss"] = halt_loss
            losses["act_steps_completed"] = float(len(completed_histories))
        return losses, lr, global_step
