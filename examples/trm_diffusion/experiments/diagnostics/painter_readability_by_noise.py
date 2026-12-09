# ABOUTME: How much of the target the flow painter's x_t still carries per noise level, read through the painter's own
# ABOUTME: one-step x0 prediction (condition off) and scored by the task's eval; plus the readability-matched lam schedule.
"""Painter-proxy readability r(n) per noise level, and the x0 -> x_t curriculum schedule it implies.

Per target image and noise level n (t = 1 - n/100): x_t = t x0 + (1 - t) noise_scale eps (one eps per image, shared
by all levels), the painter with the null condition (as the blinded thinker runs train it) predicts x0 in one step,
and the task's own eval scores that prediction against the ground truth:
  sudoku  the MNIST cell classifier of SudokuEvalCallback (evaluate_grids): cell_acc on blank cells (primary)
  clevr   DINO + SigLIP of ClevrMetricsCallback (_score_image): rel_readable = satisfied GT relations / all GT relations
          (primary; unmatched objects count as failed), obj_readable = GT objects matched with all 4 attributes /
          GT objects, plus the eval's own recall and spatial_acc (satisfied / checkable relations)
The detector and classifiers never saw noisy images, so the painter's denoising stands in for "what x_t shows".

F(lam) = E_t r(100 lam (1 - t)) under the painter's logit-normal training t, and the schedule lam(u) (u = step /
ramp steps) that makes F fall linearly, as experiments/diagnostics/digit_readability_by_noise.py (whose CNN reader
this proxy is checked against on Sudoku). The schedule is invariant to affine rescaling of r, so the eval's
imperfect clean-image score does not matter, only the shape of r(n).

Usage (from examples/trm_diffusion; CLEVR: never on CUDA index 0, where GroundingDINO silently detects nothing):
    python experiments/diagnostics/painter_readability_by_noise.py --task sudoku
    python experiments/diagnostics/painter_readability_by_noise.py --task clevr --painter <clevr painter ckpt>
    ... --smoke   # 8 targets, levels 0 50 100
"""
import argparse
import dataclasses
import datetime
import json
import random
import socket
import subprocess
import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from PIL import Image  # noqa: E402


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datasets.data_sample import collate_data_samples  # noqa: E402
from experiments.curriculum_lambda_profile import BUILD_PAINTER, run_overrides  # noqa: E402
from factory import build_datasets, build_model  # noqa: E402


DEFAULTS = {  # task -> (launcher run for the config, painter checkpoint, primary metric)
    "sudoku": ("mnist_thinker_p16_cond_act_cur30000", BUILD_PAINTER, "cell_acc"),
    "clevr": ("clevr_thinker_cnn", None, "rel_readable"),
}


@torch.no_grad()
def one_step_x0(painter, images01: torch.Tensor, sample, noise: torch.Tensor, level: float) -> torch.Tensor:
    """The null-condition painter's x0 prediction from x_t at `level`, decoded to [0, 1]."""
    x0 = painter.to_model_range(images01)
    t = torch.full((x0.shape[0],), 1.0 - level / 100.0, device=x0.device)
    t4 = t.view(-1, 1, 1, 1)
    x_t = t4 * x0 + (1 - t4) * painter.noise_scale * noise
    st = painter.null_condition_sample(dataclasses.replace(sample, x_noisy=x_t, timesteps=t, painter_hidden=None))
    dt = getattr(painter, "painter_dtype", None)
    with torch.autocast(device_type="cuda", dtype=dt, enabled=dt is not None):
        v = painter(st, None).pred.float()
    x0_hat = x_t + (1 - t4).clamp_min(painter.velocity_clamp) * v  # inverts painter.velocity exactly
    return painter.decode_for_eval(x0_hat)


def sudoku_rows(cfg, painter, n: int, levels: list, batch: int, seed: int, dev) -> list[dict]:
    from eval.mnist_eval import evaluate_grids

    callback = instantiate(cfg.eval_callbacks[0])
    assert callback.eval_clf is not None, "SudokuEvalCallback without its cell classifier"
    _, val_ds = build_datasets(cfg)
    val_ds._rng = np.random.default_rng(seed)
    items = [val_ds[i] for i in range(n)]
    gen = torch.Generator(device=dev).manual_seed(seed)
    sums = {lv: {"cell_acc": 0.0, "n": 0} for lv in levels}
    for b0 in range(0, n, batch):
        s = collate_data_samples(items[b0:b0 + batch]).to(dev)
        noise = torch.randn(s.images.shape, generator=gen, device=dev)
        for lv in levels:
            img = one_step_x0(painter, s.images, s, noise, lv)
            if b0 == 0 and lv == levels[0]:
                print(f"first batch: images {tuple(s.images.shape)} [{s.images.min():.2f}, {s.images.max():.2f}], "
                      f"x0_hat {tuple(img.shape)} {img.dtype}", flush=True)
            acc = evaluate_grids(img, s.solution, callback.eval_clf, callback.cell_size, given_masks=s.solution_mask)
            sums[lv]["cell_acc"] += acc["cell_acc"] * len(img)
            sums[lv]["n"] += len(img)
    rows = [{"noise": lv, "cell_acc": sums[lv]["cell_acc"] / sums[lv]["n"], "n": sums[lv]["n"]} for lv in levels]
    for r in rows:
        print(f"  noise {r['noise']:5.1f}: cell_acc {r['cell_acc']:.3f}", flush=True)
    return rows


def clevr_rows(cfg, painter, n: int, levels: list, batch: int, seed: int, dev) -> list[dict]:
    from eval.clevr_eval_callbacks import ORIG_H, ORIG_W, ClevrMetricsCallback, _scene_to_data_sample
    from eval.evaluate_clevr import _score_image

    [cb_cfg] = [c for c in cfg.eval_callbacks if c._target_.endswith("ClevrMetricsCallback")]
    cb: ClevrMetricsCallback = instantiate(cb_cfg, with_target_image=True)
    cb._load(dev)
    H, l_vec, f_vec, sz_thresh = cb._calibration
    eval_models = cb._eval_models
    scenes = random.Random(seed).sample(cb._scenes, n)
    samples = [
        _scene_to_data_sample(
            s, cb._mode, image_dir=cb._image_dir, transform=cb._transform, reveal_n_objects=cb._reveal_n_objects,
            reveal_radius_frac=cb._reveal_radius_frac, include_centroid_mask=cb._include_centroid_mask,
            centroid_mask_presence_only=cb._centroid_mask_presence_only, mask_size=cb._image_size // 8,
            H_inv=cb._H_inv, with_target_image=True,
        )
        for s in scenes
    ]
    n_rel = [sum(len(tg) for lists in s["relationships"].values() for tg in lists) for s in scenes]
    gen = torch.Generator(device=dev).manual_seed(seed)
    keys = ("t_req", "v_matches", "perf", "t_rel", "c_rel")
    sums = {lv: dict.fromkeys(keys, 0) for lv in levels}
    for b0 in range(0, n, batch):
        s = collate_data_samples(samples[b0:b0 + batch]).to(dev)
        noise = torch.randn(s.images.shape, generator=gen, device=dev)
        for lv in levels:
            imgs = one_step_x0(painter, s.images, s, noise, lv)
            if b0 == 0 and lv == levels[0]:
                print(f"first batch: images {tuple(s.images.shape)} [{s.images.min():.2f}, {s.images.max():.2f}], "
                      f"x0_hat {tuple(imgs.shape)} {imgs.dtype}", flush=True)
            for img, scene in zip(imgs, scenes[b0:b0 + batch]):
                pil = Image.fromarray((img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
                inc = _score_image(pil.resize((ORIG_W, ORIG_H), Image.BILINEAR), scene["objects"],
                                   scene["relationships"], H, l_vec, f_vec, sz_thresh, *eval_models)
                for k in keys:
                    sums[lv][k] += inc[k]
        print(f"  scenes {min(b0 + batch, n)}/{n} done", flush=True)
    rows = []
    for lv in levels:
        m = sums[lv]
        rows.append({
            "noise": lv, "rel_readable": m["c_rel"] / sum(n_rel), "obj_readable": m["perf"] / m["t_req"],
            "recall": m["v_matches"] / m["t_req"], "spatial_acc": m["c_rel"] / max(1, m["t_rel"]), "n": n, **m,
        })
        print(f"  noise {lv:5.1f}: rel_readable {rows[-1]['rel_readable']:.3f}  obj_readable "
              f"{rows[-1]['obj_readable']:.3f}  recall {rows[-1]['recall']:.3f}  spatial_acc "
              f"{rows[-1]['spatial_acc']:.3f}", flush=True)
    return rows


def schedule(levels: np.ndarray, r: np.ndarray, t_mean: float, t_std: float, seed: int) -> dict:
    """F(lam) under the painter's training t, and the lam knots (u = 0, .05, .., 1) along which F falls linearly."""
    t = torch.sigmoid(torch.randn(200_000, generator=torch.Generator().manual_seed(seed)) * t_std + t_mean)
    noise = 100.0 * (1.0 - t.clamp(1e-5, 1 - 1e-5).numpy())
    lam_fine = np.linspace(0.0, 1.0, 1001)
    f_fine = np.array([np.interp(lam * noise, levels, r).mean() for lam in lam_fine])
    f_mono = np.minimum.accumulate(f_fine)  # r is measured with noise: F may rise by a hair
    u = np.linspace(0.0, 1.0, 21)
    targets = f_mono[0] - u * (f_mono[0] - f_mono[-1])
    knots = np.interp(-targets, -f_mono, lam_fine)
    knots[0], knots[-1] = 0.0, 1.0
    lam_grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    return {"lam": lam_grid.tolist(), "F": np.interp(lam_grid, lam_fine, f_fine).tolist(),
            "F_max_rise": float(np.max(np.diff(f_fine))), "knots": [round(float(k), 4) for k in knots],
            "lam_fine": lam_fine, "f_fine": f_fine,
            "noise_quantiles": {q: float(np.quantile(noise, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(DEFAULTS), required=True)
    ap.add_argument("--run", default=None, help="wcss_mmdit.sh run for the config (default per task)")
    ap.add_argument("--painter", default=None, help="painter checkpoint (default per task)")
    ap.add_argument("--clevr-root", default="cache_dir")
    ap.add_argument("--n", type=int, default=None, help="targets (default sudoku 1024 puzzles, clevr 256 scenes)")
    ap.add_argument("--step", type=float, default=5.0, help="noise-level grid spacing")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default results/painter_readability_by_noise/<timestamp>_<task>")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run, painter_ckpt, primary = DEFAULTS[args.task]
    run, painter_ckpt = args.run or run, args.painter or painter_ckpt
    assert painter_ckpt is not None, f"--painter is required for {args.task}"
    n = args.n or (1024 if args.task == "sudoku" else 256)
    levels = [float(v) for v in np.arange(0.0, 100.0 + 1e-9, args.step)]
    if args.smoke:
        n, levels = 8, [0.0, 50.0, 100.0]
    dev = torch.device("cuda")
    out = Path(args.out or f"results/painter_readability_by_noise/{datetime.datetime.now():%Y%m%d_%H%M%S}_{args.task}")
    out.mkdir(parents=True, exist_ok=False)
    overrides = run_overrides(run) + [f"painter.checkpoint={painter_ckpt}", "train.compile=false",
                                      "run.wandb_project=null"]
    if args.task == "clevr":
        overrides.append(f"data.clevr_root={args.clevr_root}")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], capture_output=True, text=True).stdout.strip())
    meta = {"command": " ".join(sys.argv), "args": vars(args), "n": n, "levels": levels, "overrides": overrides,
            "git_sha": sha, "dirty": dirty, "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(dev),
            "started": datetime.datetime.now().isoformat(timespec="seconds")}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"out: {out}", flush=True)

    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    painter = build_model(cfg, instantiate(cfg.diffusion)).painter.to(dev).eval()
    assert painter.objective == "flow", painter.objective
    print(f"painter {painter_ckpt}: noise_scale {painter.noise_scale}, velocity_clamp {painter.velocity_clamp}, "
          f"training t ~ logit-normal({painter.t_logit_mean}, {painter.t_logit_std}), dtype {painter.painter_dtype}, "
          f"ranges pixel {painter.pixel_range} model {painter.model_range}", flush=True)
    rows_fn = sudoku_rows if args.task == "sudoku" else clevr_rows
    rows = rows_fn(cfg, painter, n, levels, args.batch, args.seed, dev)

    r = np.array([row[primary] for row in rows])
    sch = schedule(np.array(levels), r, painter.t_logit_mean, painter.t_logit_std, args.seed)
    print(f"F max rise between neighbours: {sch['F_max_rise']:.5f}")
    print("F(lam): " + " ".join(f"{a:.2f}:{b:.3f}" for a, b in zip(sch["lam"], sch["F"])))
    print("knots: " + " ".join(f"{k:.3f}" for k in sch["knots"]))
    lam_fine, f_fine = sch.pop("lam_fine"), sch.pop("f_fine")
    (out / "results.json").write_text(json.dumps({"task": args.task, "primary": primary, "rows": rows, **sch},
                                                 indent=1))

    metrics = [k for k in rows[0] if k not in ("noise", "n", "t_req", "v_matches", "perf", "t_rel", "c_rel")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k in metrics:
        ax[0].plot(levels, [row[k] for row in rows], "-" if k == primary else "--", label=k)
    ax[0].set(xlabel="noise level 100(1-t)", ylabel="score of the one-step x0", title=f"{args.task}: readability")
    ax[0].legend()
    ax[1].plot(lam_fine, f_fine)
    ax[1].set(xlabel="lam", ylabel=f"F(lam) ({primary})", title="E_t r(100 lam (1-t))")
    u = np.linspace(0, 1, 21)
    ax[2].plot(u, sch["knots"], "o-", label="F-matched")
    ax[2].plot(u, u, ":", label="linear")
    ax[2].set(xlabel="step / ramp steps", ylabel="lam", title="schedule")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out / "readability.png", dpi=120)

    lines = [
        f"# Painter-proxy readability vs noise ({args.task}) and the F-matched schedule", "",
        f"`{meta['command']}`: {n} targets, the null-condition painter's one-step x0 from x_t scored by the task's "
        f"eval (see the script's docstring); primary metric `{primary}`. Painter `{painter_ckpt}`, training t ~ "
        f"logit-normal({painter.t_logit_mean}, {painter.t_logit_std}), noise quantiles 10/25/50/75/90% = "
        + " / ".join(f"{v:.0f}" for v in sch["noise_quantiles"].values()) + ".", "",
        "![readability](readability.png)", "", "| noise | " + " | ".join(metrics) + " |",
        "|---|" + "---|" * len(metrics),
    ]
    lines += [f"| {row['noise']:.0f} | " + " | ".join(f"{row[k]:.3f}" for k in metrics) + " |" for row in rows]
    lines += ["", f"**F(lam)** ({primary})", "", "| lam | F |", "|---|---|"]
    lines += [f"| {a:.2f} | {b:.3f} |" for a, b in zip(sch["lam"], sch["F"])]
    lines += ["", "**F-matched schedule**, lam at step / ramp = 0, 0.05, ..., 1:", "",
              "`[" + ",".join(f"{k:.3f}".rstrip("0").rstrip(".") if k not in (0, 1) else str(int(k))
                              for k in sch["knots"]) + "]`"]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/results.md")


if __name__ == "__main__":
    main()
