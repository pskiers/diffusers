# ABOUTME: Single-step diagnostic for x0 -> x_t curriculum thinkers: velocity loss steered (thinker reads
# ABOUTME: x0 + lam (x_t - x0)) vs the painter alone, per noise level and lam, plus how much steering moves the output.
"""Per checkpoint, per flow noise level 100 (1 - t) and per lam: on the same val puzzles and noise,

  ratio  = steered velocity MSE / unsteered (painter alone, no translator) velocity MSE   (< 1: the thinker helps)
  move   = ||steered pred - unsteered pred|| / ||unsteered pred||                       (0: steering is off)

The thinker runs as in eval (its ACT halting); x0 is the solution image; lam 1 = the thinker reads x_t.

Usage (from examples/trm_diffusion):
    python experiments/diagnostics/curriculum_gain_by_t.py --run mnist_thinker_p16_cond_act_cur30000 \\
        cur_10k=<ckpt> ... [--lams 0 0.5 1] [--noise 90 70 50 30 10] [--n 512] --out results/...
"""
import argparse
import dataclasses
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from curriculum_lambda_profile import BUILD_PAINTER, load_with_ema, run_overrides  # noqa: E402
from datasets.data_sample import collate_data_samples  # noqa: E402
from factory import build_datasets, build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="label=path")
    ap.add_argument("--run", required=True)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--noise", nargs="+", default=["mix", "90", "70", "50", "30", "10"],
                    help='100 (1 - t), or "mix": the training draw of t (fixed seed), as the training loss sees it')
    ap.add_argument("--n", type=int, default=512, help="val puzzles")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    overrides = run_overrides(args.run) + [f"painter.checkpoint={BUILD_PAINTER}", "train.compile=false",
                                           "run.wandb_project=null"]
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    cfg.eval_callbacks = None
    model = build_model(cfg, instantiate(cfg.diffusion)).to(dev)
    painter = model.painter
    _, eval_ds = build_datasets(cfg)
    eval_ds._rng = np.random.default_rng(0)  # each cell's MNIST digit: fixed renderings
    batches = [collate_data_samples([eval_ds[i] for i in range(a, min(a + args.batch, args.n))])
               for a in range(0, args.n, args.batch)]
    gen = torch.Generator(device=dev).manual_seed(0)
    noises = [torch.randn((len(b.images), *painter.noise_shape), device=dev, generator=gen) * painter.noise_scale
              for b in batches]
    print(f"{args.n} puzzles in {len(batches)} batches; noise levels {args.noise}; lams {args.lams}")

    rows = []
    for spec in args.ckpts:
        label, path = spec.split("=", 1)
        load_with_ema(model, path)
        model.eval()
        for nl in args.noise:
            acc = {lam: [0.0, 0.0, 0.0] for lam in args.lams}  # steered SSE, unsteered SSE, move
            for i, (b, noise) in enumerate(zip(batches, noises)):
                with torch.no_grad():
                    torch.manual_seed(1000 + i)  # "mix": the same training draw of t and noise for every checkpoint
                    s = painter._prepare_training_sample(b, dev)
                    x0 = s.images
                    if nl != "mix":
                        t = 1.0 - int(nl) / 100.0
                        x_t = x0 * t + noise * (1.0 - t)
                        s = dataclasses.replace(s, x_noisy=x_t, timesteps=torch.full((len(x0),), t, device=dev),
                                                target=(x0 - x_t) / max(1.0 - t, painter.velocity_clamp))
                    target = s.target
                    s = dataclasses.replace(s, thinker_x0=x0, painter_hidden=None)
                    s = painter.fill_runtime_fields(s)
                    uns = painter(s, None).pred.float()
                    for lam in args.lams:
                        model.eval_x0_lam = lam
                        st = model(s).pred.float()
                        model.eval_x0_lam = None
                        acc[lam][0] += (st - target).pow(2).flatten(1).mean(1).sum().item()
                        acc[lam][1] += (uns - target).pow(2).flatten(1).mean(1).sum().item()
                        acc[lam][2] += ((st - uns).flatten(1).norm(dim=1) / uns.flatten(1).norm(dim=1)).sum().item()
            for lam, (sse_s, sse_u, mv) in acc.items():
                row = {"label": label, "noise": nl, "lam": lam, "ratio": sse_s / sse_u, "move": mv / args.n,
                       "mse_steered": sse_s / args.n, "mse_unsteered": sse_u / args.n}
                rows.append(row)
            print(f"{label} noise {nl}: " + "  ".join(
                f"lam {r['lam']}: ratio {r['ratio']:.3f} move {r['move']:.3f}"
                for r in rows if r["label"] == label and r["noise"] == nl))
            (out / "results.json").write_text(json.dumps(rows, indent=1))

    lines = [f"# Steered / unsteered velocity MSE by noise level and lam (`{args.run}`)", "",
             f"{args.n} val puzzles, fixed noise (mix: the training draw of t); ratio < 1: the thinker helps; move = relative output change. "
             f"Command: `{' '.join(sys.argv)}` ({datetime.datetime.now():%Y-%m-%d %H:%M})", ""]
    for lb in dict.fromkeys(r["label"] for r in rows):
        lines += [f"**{lb}** (ratio / move)", "", "| noise | " + " | ".join(f"lam {l:g}" for l in args.lams) + " |",
                  "|---|" + "---|" * len(args.lams)]
        for nl in args.noise:
            cells = {r["lam"]: r for r in rows if r["label"] == lb and r["noise"] == nl}
            lines.append(f"| {nl} | " + " | ".join(f"{cells[l]['ratio']:.3f} / {cells[l]['move']:.3f}"
                                                    for l in args.lams) + " |")
        lines.append("")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/results.md")


if __name__ == "__main__":
    main()
