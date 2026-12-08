# ABOUTME: Sudoku sampling accuracy of p16 thinker checkpoints with the thinker reading the x0 -> x_t curriculum's
# ABOUTME: input x0 + lam (x_t - x0) at a grid of lam (model.eval_x0_lam): where does the thinker start failing?
"""Accuracy-vs-lam profile of thinker-stage checkpoints (wcss_mmdit.sh `_cur<n>` runs and their controls).

Each checkpoint is built from its launcher run name (the run's own overrides), loaded with its EMA weights (as
train_trm.py's eval), and evaluated with the run's own SudokuEvalCallback and sampler at every lam: the thinker's
CNN reads x0 + lam (x_t - x0), x_t the sampler's state and x0 the solution image. "x_t" in --lams is the plain eval
(model.eval_x0_lam None, = the run's val/puzzle_acc up to sampling noise). The same digit renderings and noise seed
for every (checkpoint, lam).

Usage (from examples/trm_diffusion):
    python experiments/curriculum_lambda_profile.py --run mnist_thinker_p16_cond_act_cur30000 \\
        cur_10k=<ckpt> cur_20k=<ckpt> [--lams x_t 0 0.5 1] [--num-samples 1024] [--out results/...]
    ... --smoke   # 16 samples, lams x_t 0 1
"""
import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import DataLoader


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from factory import build_datasets, build_model  # noqa: E402
from models.utility_models import strip_compiled_prefix  # noqa: E402


BUILD_PAINTER = "runs/local_rope_debug/ckpt/painter_p16.pt"  # only to build; every checkpoint carries its painter


def run_overrides(run: str) -> list[str]:
    """The launcher's Hydra overrides for `run` (its dry run, minus the cluster-only ones)."""
    out = subprocess.run(
        ["bash", "slurm_scripts/wcss_mmdit.sh", run], env={**os.environ, "DRY_RUN": "1"},
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out[:2] == ["python", "train_trm.py"], out[:2]
    return [o for o in out[2:] if not o.startswith(("data.num_workers=", "run.output_dir=", "painter.checkpoint="))]


def load_with_ema(model: torch.nn.Module, path: str) -> int:
    """The checkpoint's weights with its EMA shadow over the tracked ones; returns the number of EMA tensors."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sd = strip_compiled_prefix(ckpt["model_state"])
    ema = strip_compiled_prefix(ckpt["ema_state"]) if ckpt.get("ema_state") else {}
    ema = {k: v for k, v in ema.items() if k in sd}  # the shadow also holds non-persistent buffers (rotary caches)
    assert ema, "expected an EMA shadow"
    sd.update(ema)
    model.load_state_dict(sd)
    return len(ema)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="label=path")
    ap.add_argument("--run", required=True, help="wcss_mmdit.sh run name the checkpoints come from")
    ap.add_argument("--lams", nargs="+", default=["x_t", "0", "0.25", "0.3333", "0.5", "0.6667", "0.75", "1"])
    ap.add_argument("--num-samples", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default results/curriculum_lambda_profile/<timestamp>")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.lams, args.num_samples = ["x_t", "0", "1"], 16
    dev = torch.device("cuda")
    out = Path(args.out or f"results/curriculum_lambda_profile/{datetime.datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=False)
    overrides = run_overrides(args.run) + [
        f"painter.checkpoint={BUILD_PAINTER}", "train.compile=false", "run.wandb_project=null",
        f"eval_callbacks.0.num_samples={args.num_samples}",
    ]
    if args.smoke:
        overrides.append("eval.batch_size=8")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], capture_output=True, text=True).stdout.strip())
    meta = {
        "command": " ".join(sys.argv), "args": vars(args), "overrides": overrides, "git_sha": sha, "dirty": dirty,
        "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(dev),
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"out: {out}\n{json.dumps(meta, indent=1)}")

    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    callback = instantiate(cfg.eval_callbacks[0])
    callback.also_at_ramp_lam = False  # the lam grid below replaces the in-run pass at the training lam
    model = build_model(cfg, instantiate(cfg.diffusion)).to(dev)
    _, eval_ds = build_datasets(cfg)
    eval_dl = DataLoader(
        eval_ds, batch_size=cfg.eval.batch_size, shuffle=False, num_workers=0, drop_last=True,
        collate_fn=getattr(type(eval_ds), "collate_fn", None),
    )
    acc = SimpleNamespace(is_main_process=True, device=dev)
    print(f"sampler: {model.sampling_pipeline.num_inference_steps} steps, eval batch {cfg.eval.batch_size}")

    rows = []
    for spec in args.ckpts:
        label, path = spec.split("=", 1)
        n_ema = load_with_ema(model, path)
        model.eval()
        print(f"\n{label}: {path} ({n_ema} EMA tensors)")
        for lam in args.lams:
            model.eval_x0_lam = None if lam == "x_t" else float(lam)
            torch.manual_seed(args.seed)
            eval_ds._rng = np.random.default_rng(args.seed)  # each cell's MNIST digit: the same renderings every eval
            t0 = time.time()
            with torch.no_grad():
                res = callback(model, eval_dl, acc)
            model.eval_x0_lam = None
            res.pop("samples", None)
            row = {"label": label, "ckpt": path, "lam": lam, **res, "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            print(f"  lam {lam}: puzzle_acc {res['puzzle_acc']:.4f}  cell_acc {res['cell_acc']:.4f}  ({row['seconds']} s)")
            (out / "results.json").write_text(json.dumps(rows, indent=1))

    labels = list(dict.fromkeys(r["label"] for r in rows))
    lines = [
        f"# Accuracy vs the curriculum's lam (`{args.run}`)",
        "",
        f"Thinker reads x0 + lam (x_t - x0) at every sampling step; {args.num_samples} val puzzles, the run's own "
        f"sampler, EMA weights, seed {args.seed}. `x_t` = the plain eval. Command: `{meta['command']}`",
        "",
    ]
    for metric in ("puzzle_acc", "cell_acc"):
        lines += [f"**{metric}**", "", "| checkpoint | " + " | ".join(args.lams) + " |",
                  "|---|" + "---|" * len(args.lams)]
        for lb in labels:
            vals = {r["lam"]: r[metric] for r in rows if r["label"] == lb}
            lines.append(f"| {lb} | " + " | ".join(f"{vals[l]:.3f}" for l in args.lams) + " |")
        lines.append("")
    lines += ["Checkpoints: " + ", ".join(f"{lb} = `{p}`" for lb, p in (s.split("=", 1) for s in args.ckpts))]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}/results.md")


if __name__ == "__main__":
    main()
