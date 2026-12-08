# ABOUTME: Swap test for Sudoku thinker-stage checkpoints: the painter is conditioned on puzzle A while the thinker reads
# ABOUTME: puzzle B (another puzzle of the batch); per cell, does the output follow A's solution, B's, or neither?
"""Puzzle swap test: who carries the solution, the painter's own condition or the thinker's steering?

For every val puzzle A, the painter gets A as its condition and the thinker gets puzzle B (the next puzzle of the
batch) through the thinker_sees_x0="condition" path (the thinker's condition image replaced, the painter's input
unchanged), with x_t shared as in normal sampling. The no-swap control gives the thinker A itself and must reproduce
the run's own accuracy. Both use the same sampling noise. Each generated cell is classified and compared with A's
and B's solutions on cells blank in A where the two solutions differ, split by whether the cell is a given of B
(the thinker sees that digit) or blank in both.

Usage (from examples/trm_diffusion):
    python experiments/thinker_puzzle_swap.py <overrides.txt> label=<ckpt> ... [--num-samples 1024]
<overrides.txt>: the run's thinker-stage Hydra overrides, one per line (e.g. from `DRY_RUN=1 wcss_mmdit.sh <run>`).
"""
import argparse
import dataclasses
import datetime
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import DataLoader


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.mnist_eval import load_or_train_classifier  # noqa: E402
from factory import build_datasets, build_model  # noqa: E402
from models.utility_models import strip_compiled_prefix  # noqa: E402


def load_ema(model: torch.nn.Module, path: str) -> int:
    """The checkpoint's weights with EMA over them where tracked (as train_trm.py's eval); returns its step."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sd = strip_compiled_prefix(ckpt["model_state"])
    ema = strip_compiled_prefix(ckpt["ema_state"]) if ckpt.get("ema_state") else {}
    sd.update({k: v for k, v in ema.items() if k in sd})
    model.load_state_dict(sd)
    return int(ckpt["step"])


def cell_preds(images: torch.Tensor, clf, cell: int) -> torch.Tensor:
    """(B, 1, 9c, 9c) in [0, 1] -> (B, 81) classified digits 0-8."""
    b = images.shape[0]
    cells = images.unfold(2, cell, cell).unfold(3, cell, cell).permute(0, 2, 3, 1, 4, 5).reshape(b * 81, 1, cell, cell)
    return clf(cells).argmax(1).reshape(b, 81)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("overrides")
    ap.add_argument("ckpts", nargs="+", help="label=path")
    ap.add_argument("--num-samples", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/thinker_puzzle_swap")
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(args.out) / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    ov = [line.strip() for line in open(args.overrides) if line.strip()]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], capture_output=True, text=True).stdout.strip())
    meta = {"command": " ".join(sys.argv), "overrides": ov, "args": vars(args), "git_sha": sha, "dirty": dirty,
            "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(dev),
            "started": datetime.datetime.now().isoformat(timespec="seconds")}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"out: {out}")

    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=ov + ["run.wandb_project=null", f"eval.batch_size={args.batch_size}"])
    assert cfg.train.get("thinker_sees_x0") is None, "the swap uses thinker_sees_x0 itself"
    cb = cfg.eval_callbacks[0]
    clf = load_or_train_classifier(cb.classifier_path, None, cb.cell_size, "cuda").eval()
    cfg.eval_callbacks = None
    model = build_model(cfg, instantiate(cfg.diffusion)).to(dev).eval()
    pipeline = model.sampling_pipeline
    print(f"sampling: {pipeline.num_inference_steps} steps, predictor {type(pipeline.predictor).__name__}")
    _, eval_ds = build_datasets(cfg)
    dl = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=True,
                    collate_fn=getattr(type(eval_ds), "collate_fn", None))

    rows = []
    for spec in args.ckpts:
        label, path = spec.split("=", 1)
        step = load_ema(model, path)
        for swap in (False, True):
            torch.manual_seed(args.seed)
            eval_ds._rng = np.random.default_rng(args.seed)  # the same digit renderings every pass
            n = dict.fromkeys(("puz", "full_A", "full_B", "given_A_kept"), 0)
            cells = {s: {"A": 0, "B": 0, "neither": 0} for s in ("given_in_B", "blank_in_both")}
            n_given_A = 0
            for batch in dl:
                if n["puz"] >= args.num_samples:
                    break
                sol_a, mask_a = batch["solution"].to(dev), batch["solution_mask"].bool().to(dev)
                perm = torch.roll(torch.arange(sol_a.shape[0]), 1) if swap else torch.arange(sol_a.shape[0])
                sol_b, mask_b = sol_a[perm], mask_a[perm]
                model.train_cfg.thinker_sees_x0 = None
                cond = model._batch_to_sample(batch, dev)
                cond = dataclasses.replace(cond, thinker_x0=cond.spatial_conditions[perm.to(dev)])
                model.train_cfg.thinker_sees_x0 = "condition"
                with torch.no_grad():
                    gen = model.decode_for_eval(pipeline.sample_one_batch(model, cond, dev))
                    pred = cell_preds(gen, clf, cb.cell_size)
                model.train_cfg.thinker_sees_x0 = None
                n["puz"] += pred.shape[0]
                n["full_A"] += int((pred == sol_a).all(1).sum())
                n["full_B"] += int((pred == sol_b).all(1).sum())
                n["given_A_kept"] += int(((pred == sol_a) & mask_a).sum())
                n_given_A += int(mask_a.sum())
                scored = ~mask_a & (sol_a != sol_b)
                for name, sel in (("given_in_B", scored & mask_b), ("blank_in_both", scored & ~mask_b)):
                    cells[name]["A"] += int(((pred == sol_a) & sel).sum())
                    cells[name]["B"] += int(((pred == sol_b) & sel).sum())
                    cells[name]["neither"] += int(((pred != sol_a) & (pred != sol_b) & sel).sum())
            row = {"label": label, "ckpt": path, "step": step, "swap": swap, "puzzles": n["puz"],
                   "puzzle_acc_A": n["full_A"] / n["puz"], "puzzle_acc_B": n["full_B"] / n["puz"],
                   "givens_of_A_drawn": n["given_A_kept"] / n_given_A}
            for name, c in cells.items():
                tot = sum(c.values())  # 0 in the control: A's and B's solutions are the same
                row[name] = {k: v / tot for k, v in c.items()} | {"cells": tot} if tot else None
            rows.append(row)
            print(json.dumps(row), flush=True)
            (out / "results.json").write_text(json.dumps(rows, indent=1))

    lines = [
        "# Thinker puzzle swap (painter conditioned on A, thinker reads B)", "",
        f"{args.num_samples} val puzzles, B = the next puzzle in the batch, same sampling noise for swap and control. "
        f"Cells: blank in A with sol_A != sol_B; fractions matching A's solution / B's / neither. "
        f"Command: `{meta['command']}`", "",
        "| label | step | thinker reads | puzzle acc vs A / B | A's givens drawn | given-in-B cells A / B / neither "
        "| blank-in-both cells A / B / neither |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        g, b = r["given_in_B"], r["blank_in_both"]
        split = lambda c: f"{c['A']:.3f} / {c['B']:.3f} / {c['neither']:.3f}" if c else "–"  # noqa: E731
        lines.append(
            f"| {r['label']} | {r['step']} | {'B (swap)' if r['swap'] else 'A (control)'} | "
            f"{r['puzzle_acc_A']:.3f} / {r['puzzle_acc_B']:.3f} | {r['givens_of_A_drawn']:.3f} | "
            f"{split(g)} | {split(b)} |"
        )
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/results.md")


if __name__ == "__main__":
    main()
