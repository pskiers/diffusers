# ABOUTME: Per noise level, what a CLEVR thinker's steering does to the frozen painter's x0 prediction (vs the painter
# ABOUTME: alone) and, for distillation students, how their steering code differs from their teacher's.
"""Does a thinker's steering help or hurt the painter at each noise level, and is a student's code an average?

Per val scene (one noise image per scene, shared by every model and level) and flow noise level (0 clean .. 100 pure
noise; t = 1 - level / 100), each model runs its n_sup reasoning steps on x_t, as in eval, and steers the painter:
  mse_alone   x0 MSE of the painter alone (blinded models: with the null condition, as they were trained)
  mse_steer   x0 MSE with the model's steering;  d_steer = mse_steer - mse_alone (< 0: steering helps)
  norm        mean per-token norm of the steering code: the logits at the translator's image tokens after its
              normalizing bridge (BatchNorm on running statistics), as the translator reads them
For distillation students (mode thinker_act_distill) also the teacher, which reads x0 (`_tx0`):
  d_teacher   mse with the teacher's steering - mse_alone
  dist        the training loss: MSE between student and teacher bridged codes over all tokens
  cos, ratio  per-token cosine and norm ratio (student / teacher) at the image tokens
Averaging (an MSE regression onto a target it cannot infer) predicts a student code that shrinks (ratio < 1) and
turns away from the teacher's (cos falls) at high noise, where the layout is not yet in x_t.

ABLATE=1 adds, for every model's steering (and a student's teacher's), how much of it needs position: the image-token
logits are average-pooled over f x f blocks of the token grid and broadcast back (f = 2, 4, 8 keep an 8x8 / 4x4 / 2x2
layout; f = 16 gives every token the scene mean), or permuted at random within each scene (one permutation per scene,
the same for every model and level). Columns d_steer_p<f> / d_steer_shuf (d_teacher_... for the teacher): mse with the
transformed steering - mse_alone. The translator's bridge is per-channel affine, so pooling logits = pooling the code.

    [N_SCENES=512] [LEVELS=95,90,80,70,60,50,40,30,20,10] [CLEVR_ROOT=cache_dir] \
    python experiments/diagnostics/clevr_steering_by_t.py <painter_ckpt> <out_dir> <label>=<run>=<ckpt>[=<teacher_ckpt>] ...

<run>: a clevr_thinker_cnn* run name of slurm_scripts/wcss_mmdit.sh (its dry-run overrides build the model);
<teacher_ckpt> replaces a student's teacher path. Weights: the checkpoint's EMA (as eval uses). Smoke: N_SCENES=32
LEVELS=95,30.
"""
import dataclasses
import json
import os
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from datasets.data_sample import collate_data_samples
from factory import build_model
from models.utility_models import strip_compiled_prefix

painter_ckpt, out_dir = sys.argv[1:3]
specs = [a.split("=") for a in sys.argv[3:]]
dev = torch.device("cuda")
N_SCENES = int(os.environ.get("N_SCENES", 512))
LEVELS = [float(v) for v in os.environ.get("LEVELS", "95,90,80,70,60,50,40,30,20,10").split(",")]
CLEVR_ROOT = os.environ.get("CLEVR_ROOT", "cache_dir")
B = 32
ABLATE = os.environ.get("ABLATE") == "1"
POOLS = (2, 4, 8, 16)


def overrides(run: str, teacher=None) -> list:
    """The run's train_trm.py overrides from the launcher's dry run, with local paths."""
    out = subprocess.run(
        ["bash", "slurm_scripts/wcss_mmdit.sh", run], env={**os.environ, "DRY_RUN": "1"}, capture_output=True, text=True
    )
    assert out.returncode == 0 and out.stdout.startswith("python train_trm.py"), out.stderr
    skip = ("data.clevr_root=", "run.output_dir=", "painter.checkpoint=", "eval", "data.num_workers=")
    ov = [o for o in out.stdout.split()[2:] if not o.startswith(skip)]
    ov += [f"data.clevr_root={CLEVR_ROOT}", f"painter.checkpoint={painter_ckpt}", "run.wandb_project=null"]
    if teacher is not None:
        ov.append(f"++train.distill_teacher_checkpoint={teacher}")
    return ov


def load(run: str, ckpt: str, teacher=None):
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=overrides(run, teacher))
    cfg.eval_callbacks = None
    model = build_model(cfg, instantiate(cfg.diffusion)).to(dev)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = {**strip_compiled_prefix(ck["model_state"]), **strip_compiled_prefix(ck["ema_state"] or {})}
    res = model.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if not k.startswith("painter.")]
    assert not missing, f"{ckpt} lacks {missing[:5]}"
    print(f"loaded {ckpt} (step {ck.get('step')}): EMA {ck['ema_state'] is not None}, "
          f"unexpected {len(res.unexpected_keys)}", flush=True)
    return model.eval(), cfg


def bridge(model, logits):
    bn = model.thinker_painter_translator._norm
    out = F.batch_norm(logits.float().transpose(1, 2), bn.running_mean, bn.running_var, bn.weight, bn.bias,
                       training=False, eps=bn.eps)
    return out.transpose(1, 2)


def painter_alone(model, st):
    p = model.painter
    ps = p.null_condition_sample(st) if model.train_cfg.force_unconditional_painter else st
    dt = getattr(p, "painter_dtype", None)
    with torch.autocast(device_type="cuda", dtype=dt, enabled=dt is not None):
        return p(ps, None).pred


def x0_mse(model, st, v):
    t4 = st.timesteps.float().view(-1, 1, 1, 1)
    x0_hat = st.x_noisy.float() + (1 - t4) * v.float()  # flow: velocity -> x0
    return (x0_hat - st.images.float()).pow(2).flatten(1).mean(1)


def think(model, thinker, enc, st):
    z_H, z_L = (z.to(dev) for z in thinker.get_initial_states(enc.shape[0]))
    for _ in range(model.n_sup):
        logits, z_H, z_L = thinker.reasoning_step(enc, z_H, z_L, st.puzzle_id, timesteps=st.timesteps)
    return logits


def variants(logits, img, grid, perm):
    """name -> logits with the image tokens pooled over f x f token blocks (row-major grid) or permuted."""
    out = {}
    tok = logits[:, img]
    b, n, c = tok.shape
    assert n == grid * grid, (n, grid)
    for f in POOLS:
        g = F.avg_pool2d(tok.float().transpose(1, 2).reshape(b, c, grid, grid), f)
        g = g.repeat_interleave(f, 2).repeat_interleave(f, 3).reshape(b, c, n).transpose(1, 2)
        v = logits.clone()
        v[:, img] = g.to(logits.dtype)
        out[f"p{f}"] = v
    v = logits.clone()
    v[:, img] = torch.gather(tok, 1, perm[:, :, None].expand(-1, -1, c))
    out["shuf"] = v
    return out


def steer(model, st, logits):
    scale_fn = getattr(model.loss_fn, "scale_logits_for_painter", None)
    return model.run_painter(st, scale_fn(logits) if scale_fn is not None else logits)


@torch.no_grad()
def measure(model, batches):
    p = model.painter
    assert getattr(p, "objective", None) == "flow", "noise levels are implemented for flow painters"
    tr = model.thinker_painter_translator
    img = slice(getattr(tr, "slice_start", 0), getattr(tr, "slice_start", 0) + tr._grid ** 2)
    is_student = hasattr(model, "teacher_thinker")
    rows = {lv: [] for lv in LEVELS}
    for i, b in enumerate(batches):
        with torch.random.fork_rng(devices=[dev]):
            torch.manual_seed(500 + i)
            [d] = model.prep_mb_data([b], dev)
            noise = torch.randn_like(d["sample"].images)
            perm = torch.argsort(torch.rand(d["sample"].images.shape[0], tr._grid ** 2, device=dev), dim=1)
        s = d["sample"]
        for lv in LEVELS:
            t = torch.full((s.images.shape[0],), 1 - lv / 100, device=dev)
            t4 = t[:, None, None, None]
            st = dataclasses.replace(s, x_noisy=s.images * t4 + noise * p.noise_scale * (1 - t4), timesteps=t,
                                     painter_hidden=None)
            st = p.fill_runtime_fields(st) if hasattr(p, "fill_runtime_fields") else st
            logits = think(model, model.thinker, model._encode_condition(st), st)
            alone = x0_mse(model, st, painter_alone(model, st))
            r = {"mse_alone": alone, "d_steer": x0_mse(model, st, steer(model, st, logits)) - alone,
                 "norm": bridge(model, logits)[:, img].norm(dim=-1).mean(1)}
            if ABLATE:
                for name, v in variants(logits, img, tr._grid, perm).items():
                    r[f"d_steer_{name}"] = x0_mse(model, st, steer(model, st, v)) - alone
            if is_student:
                ts = model.teacher_sample(st)
                t_logits = think(model, model.teacher_thinker, model._encode_with(model.teacher_encoder, ts,
                                                                                  model.teacher_sees_x0), ts)
                bs, bt = bridge(model, logits), bridge(model, t_logits)
                r.update({
                    "d_teacher": x0_mse(model, st, steer(model, st, t_logits)) - alone,
                    "teacher_norm": bt[:, img].norm(dim=-1).mean(1),
                    "dist": (bs - bt).pow(2).flatten(1).mean(1),
                    "cos": F.cosine_similarity(bs[:, img], bt[:, img], dim=-1).mean(1),
                    "ratio": (bs[:, img].norm(dim=-1) / bt[:, img].norm(dim=-1).clamp_min(1e-8)).mean(1),
                })
                if ABLATE:
                    for name, v in variants(t_logits, img, tr._grid, perm).items():
                        r[f"d_teacher_{name}"] = x0_mse(model, st, steer(model, st, v)) - alone
            if i == 0 and lv == LEVELS[0]:
                print(f"  first batch: x_t {tuple(st.x_noisy.shape)} {st.x_noisy.dtype}, logits {tuple(logits.shape)} "
                      f"{logits.dtype}, image tokens {img}, "
                      + ", ".join(f"{k} {v.mean():.4f}" for k, v in r.items()), flush=True)
            rows[lv].append({k: v.float().cpu() for k, v in r.items()})
    return {lv: {k: torch.cat([r[k] for r in rs]) for k in rs[0]} for lv, rs in rows.items()}


os.makedirs(out_dir, exist_ok=True)
results = {}
batches = None
for spec in specs:
    label, run, ckpt = spec[:3]
    model, cfg = load(run, ckpt, spec[3] if len(spec) > 3 else None)
    if batches is None:  # the same val scenes (and reduced-relation draws) for every model
        val_ds = instantiate(cfg.data.val_dataset)
        random.seed(1234)
        np.random.seed(1234)
        batches = [collate_data_samples([val_ds[i] for i in range(k * B, (k + 1) * B)]) for k in range(N_SCENES // B)]
    m = measure(model, batches)
    results[label] = {"run": run, "ckpt": ckpt, "blinded": bool(model.train_cfg.force_unconditional_painter),
                      "levels": {str(lv): {k: [v.mean().item(), v.std().item() / len(v) ** 0.5] for k, v in r.items()}
                                 for lv, r in m.items()}}
    del model
    torch.cuda.empty_cache()
    print(f"== {label}: {run} @ {ckpt} (blinded {results[label]['blinded']})")
    keys = list(m[LEVELS[0]])
    print("  level " + " ".join(f"{k:>12}" for k in keys))
    for lv in LEVELS:
        print(f"  {lv:5.0f} " + " ".join(f"{m[lv][k].mean():12.5f}" for k in keys), flush=True)

json.dump({"n_scenes": N_SCENES, "levels": LEVELS, "painter": painter_ckpt, "results": results},
          open(os.path.join(out_dir, "by_t.json"), "w"), indent=1)
