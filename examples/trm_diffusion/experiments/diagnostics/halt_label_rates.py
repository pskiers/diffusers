# ABOUTME: Halt-head label statistics of a thinker checkpoint: per depth, how often continuing still lowers the loss.
# ABOUTME: Calibrates train.act_halt_label_margin across painters/objectives (the BCE label is in absolute loss units).
"""For training batches (the painter's own t and noise draws), run n_sup reasoning steps from the initial state with
the checkpoint's thinker (train mode as in training, no grad; one ACT episode at a fixed x_t) and record each step's
per-sample loss: the MSE of the painter output vs its target, the loss ThinkerFrozenPainterACT labels with.
Label after step k: loss_k - min(loss_{k+1}, ..., loss_{n_sup}) > margin (train_halt_head_ragged's BCE target).

Prints per depth k: mean loss, median |loss_k - loss_{k+1}|, and the label-1 rate for absolute margins and for
margins relative to the depth-1 loss of the same sample, and the fraction of samples the checkpoint's halt head
would halt after step k (predict_halt_value <= halt_threshold, pair input (z_H, previous z_H)).

--distill: the loss is the distillation loss to the teacher's cached target (mode=thinker_act_distill overrides),
the loss ThinkerFrozenPainterDistillACT labels with.

    python experiments/diagnostics/halt_label_rates.py <overrides.txt> <painter_ckpt> <name> <ckpt> [n_batches] [--distill]
"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from datasets.data_sample import collate_data_samples
from factory import build_model
from models.utility_models import strip_compiled_prefix

distill = "--distill" in sys.argv
argv = [a for a in sys.argv if a != "--distill"]
ov_file, painter_ckpt, name, ckpt = argv[1:5]
n_batches = int(argv[5]) if len(argv) > 5 else 8
dev = torch.device("cuda")
B = 128
ABS_MARGINS = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
REL_MARGINS = [1e-3, 3e-3, 1e-2, 3e-2]

ov = [l.strip() for l in open(ov_file) if l.strip() and not l.startswith(("RUN=", "painter.checkpoint=", "eval"))]
ov += [f"painter.checkpoint={painter_ckpt}", "run.wandb_project=null"]
with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
    cfg = compose(config_name="config", overrides=ov)
cfg.eval_callbacks = None
model = build_model(cfg, instantiate(cfg.diffusion)).to(dev)
sd = strip_compiled_prefix(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"])
own = model.state_dict()
sd = {k: v for k, v in sd.items() if not (k in own and own[k].shape != v.shape)}
print(f"== {name}  ({ckpt})\nload: {model.load_state_dict(sd, strict=False)}")
model.to(dev).train()
n_sup = model.thinker.n_sup

ds = instantiate(cfg.data.train_dataset)
idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[: n_batches * B].tolist()
losses, head_halts = [], []
with torch.no_grad():
    for k in range(n_batches):
        batch = collate_data_samples([ds[i] for i in idx[k * B:(k + 1) * B]])
        torch.manual_seed(100 + k)
        [d] = model.prep_mb_data([batch], dev)
        s, z_H, z_L = d["sample"], d["z_H"], d["z_L"]
        target = model.teacher_target(s) if distill else None
        z_prev = z_H[:, 0].clone()
        per_step, halts = [], []
        for _ in range(n_sup):
            pred, logits, z_H, z_L = model.reasoning_step(s, z_H, z_L)
            if distill:
                per_step.append(model.distill_loss(logits, target))
            else:
                per_step.append((pred.float() - s.target.float()).pow(2).flatten(1).mean(1))
            halts.append(model.thinker.predict_halt_value(z_H, z_prev) <= model.halt_threshold)
            z_prev = z_H[:, 0].clone()
        losses.append(torch.stack(per_step))
        head_halts.append(torch.stack(halts).float())
L = torch.cat(losses, dim=1)  # (n_sup, N)
Hh = torch.cat(head_halts, dim=1)  # (n_sup, N): the head would halt after step k
assert L.shape == (n_sup, n_batches * B), L.shape

suffix_min = torch.flip(torch.cummin(torch.flip(L, dims=[0]), dim=0).values, dims=[0])
red = L[:-1] - suffix_min[1:]  # (n_sup - 1, N): achievable reduction after step k
rel = red / L[:1].clamp(min=1e-12)
step_delta = (L[:-1] - L[1:]).abs()

print(f"per-sample loss at depth 1: median {L[0].median():.5f}, mean {L[0].mean():.5f}; "
      f"depth {n_sup}: median {L[-1].median():.5f}")
hdr = " ".join(f"abs>{m:g}" for m in ABS_MARGINS) + " | " + " ".join(f"rel>{m:g}" for m in REL_MARGINS)
print(f"loss: {'distillation' if distill else 'painter MSE'}; head halts when predict_halt_value <= {model.halt_threshold}")
print(f"depth | mean loss | med |dl| | head halt | label-1 rate: {hdr}")
for k in range(n_sup - 1):
    a = " ".join(f"{(red[k] > m).float().mean():.2f}" for m in ABS_MARGINS)
    r = " ".join(f"{(rel[k] > m).float().mean():.2f}" for m in REL_MARGINS)
    print(f"{k + 1:5d} | {L[k].mean():.5f} | {step_delta[k].median():.2e} | {Hh[k].mean():9.2f} | {a} | {r}")
a = " ".join(f"{(red > m).float().mean():.2f}" for m in ABS_MARGINS)
r = " ".join(f"{(rel > m).float().mean():.2f}" for m in REL_MARGINS)
print(f"  all |           |          | {Hh[:-1].mean():9.2f} | {a} | {r}", flush=True)
