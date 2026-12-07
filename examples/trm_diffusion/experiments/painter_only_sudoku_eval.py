# ABOUTME: Steering-off check for joint painter + thinker runs (wcss_mmdit.sh `_joint`): Sudoku accuracy of the painter
# ABOUTME: alone (no thinker, no translator), the same code for joint thinker-stage and stage-1 painter checkpoints.
"""Painter-only Sudoku accuracy of p16 MM-DiT painters, from either kind of checkpoint:

  * a thinker-stage checkpoint (its `painter.*` weights, e.g. from a `_joint` run), or
  * a stage-1 painter checkpoint (mnist_mmdit_painter_p16).

Both are evaluated the same way: EMA weights when the checkpoint has them (as train_trm.py's eval), the painter
called with no steering at all (not the thinker's null_steering, whose zero logits still pass the translator's
bridge), CFG sampling as configs/sampling/flow_cfg.yaml, SudokuEvalCallback on the first `num_samples` val puzzles
with the same digit renderings and noise seed for every checkpoint.

Usage (from examples/trm_diffusion):
    python experiments/painter_only_sudoku_eval.py joint_10k=runs/<joint run>/checkpoint_step-10000.pt \\
        alone_10k=runs/mnist_mmdit_painter_p16/checkpoint_step-10000.pt [--steps 5 50] [--num-samples 1024]
    python experiments/painter_only_sudoku_eval.py --smoke <label>=<ckpt> ...   # 16 samples, 2 sampling steps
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


PAINTER = ["experiment=mnist_mmdit_painter", "painter.net.patch_size=16", "run.wandb_project=null"]


def painter_state(path: str) -> tuple[dict, str]:
    """The painter's weights from a checkpoint (EMA over the raw weights where tracked), and where they came from."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sd = strip_compiled_prefix(ckpt["model_state"])
    ema = strip_compiled_prefix(ckpt["ema_state"]) if ckpt.get("ema_state") else {}
    joint = any(k.startswith("painter.") for k in sd)
    if joint:
        sd = {k[len("painter."):]: v for k, v in sd.items() if k.startswith("painter.")}
        ema = {k[len("painter."):]: v for k, v in ema.items() if k.startswith("painter.")}
    n_ema = sum(k in sd for k in ema)
    sd.update({k: v for k, v in ema.items() if k in sd})
    return sd, f"{'thinker-stage painter.*' if joint else 'stage-1 painter'}, {n_ema} EMA tensors of {len(sd)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="label=path")
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 50], help="sampling steps (thinker evals use 5)")
    ap.add_argument("--num-samples", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/joint_painter_only")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.num_samples, args.batch_size = [2], 16, 8
    dev = torch.device("cuda")
    out = Path(args.out) / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], capture_output=True, text=True).stdout.strip())
    meta = {
        "command": " ".join(sys.argv),
        "args": vars(args),
        "git_sha": sha,
        "dirty": dirty,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(dev),
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"out: {out}\n{json.dumps(meta, indent=1)}")

    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=PAINTER + [f"eval.batch_size={args.batch_size}"])
    cfg.eval_callbacks[0].num_samples = args.num_samples
    callback = instantiate(cfg.eval_callbacks[0])
    painter = build_model(cfg, instantiate(cfg.diffusion)).to(dev).eval()
    _, eval_ds = build_datasets(cfg)
    eval_dl = DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=True,
        collate_fn=getattr(type(eval_ds), "collate_fn", None),
    )
    acc = SimpleNamespace(is_main_process=True, device=dev)

    rows = []
    for spec in args.ckpts:
        label, path = spec.split("=", 1)
        sd, source = painter_state(path)
        painter.load_state_dict(sd)
        print(f"\n{label}: {path} ({source})")
        for n_steps in args.steps:
            painter.sampling_pipeline = instantiate(
                cfg.sampling, num_inference_steps=n_steps, batch_size=args.batch_size
            )
            torch.manual_seed(args.seed)
            # the dataset draws each cell's MNIST digit from its own stateful rng: the same renderings every eval
            eval_ds._rng = np.random.default_rng(args.seed)
            t0 = time.time()
            with torch.no_grad():
                res = callback(painter, eval_dl, acc)
            res.pop("samples", None)
            row = {"label": label, "ckpt": path, "source": source, "sampling_steps": n_steps, **res,
                   "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            print(f"  {n_steps} steps: puzzle_acc {res['puzzle_acc']:.4f}  cell_acc {res['cell_acc']:.4f}"
                  f"  ({row['seconds']} s)")
            (out / "results.json").write_text(json.dumps(rows, indent=1))

    lines = [
        "# Painter-only Sudoku accuracy (steering off)",
        "",
        f"{args.num_samples} val puzzles, CFG sampling (configs/sampling/flow_cfg.yaml), seed {args.seed}, "
        f"EMA weights where present. Command: `{meta['command']}`",
        "",
        "| label | sampling steps | puzzle_acc | cell_acc | constraint_puzzle_acc | checkpoint |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['sampling_steps']} | {r['puzzle_acc']:.4f} | {r['cell_acc']:.4f} | "
            f"{r['constraint_puzzle_acc']:.4f} | `{r['ckpt']}` ({r['source']}) |"
        )
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}/results.md")


if __name__ == "__main__":
    main()
