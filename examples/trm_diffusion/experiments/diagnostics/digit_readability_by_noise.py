# ABOUTME: How readable the Sudoku solution digits are in the flow painter's x_t at each noise level (a Gaussian-optimal
# ABOUTME: linear reader per cell), the x0 -> x_t curriculum's copyable fraction F(lam), and a schedule matched to F.
"""Digit readability vs noise level, and the curriculum schedule it implies.

The x0 -> x_t curriculum's thinker input x0 + lam (x_t - x0) is x_t's own noise draw at lam times its noise level
(100 (1 - t) -> 100 lam (1 - t)). So how many solution digits the thinker can copy from its input at lam is
F(lam) = E_t[r(100 lam (1 - t))], t the painter's training timestep draw (logit-normal) and r(n) the fraction of
cells whose digit is readable at noise level n.

r(n): per 16x16 cell (painter model range), a linear Gaussian classifier with the class means and pooled
within-class covariance S fitted on clean training cells; at noise level n (t = 1 - n/100, noise std
sigma = (1 - t) noise_scale) the cell is t x0 + sigma eps, whose class-conditional covariance is t^2 S + sigma^2 I,
so the reader is the Bayes-optimal one if digits were Gaussian per class (about .87 on clean cells). The CNN reader
(the default for F and the schedule): a small CNN on the noisy cell plus a constant t channel, trained on the same
cells with a fresh noise level ~ U[0, 100] and noise draw per batch (about .99 on clean cells). Both are lower
bounds on what the thinker's CNN, which sees the whole grid, could read.

Schedule: lam(u), u = step / ramp steps in [0, 1], with F(lam(u)) falling linearly from F(0) to F(1): the copyable
fraction drops at a constant rate per step, so the ramp spends its steps where digits stop being readable.

Usage (from examples/trm_diffusion):
    python experiments/diagnostics/digit_readability_by_noise.py [--run mnist_thinker_p16_cond_act_cur30000]
    ... --smoke   # 64 / 16 puzzles, a coarse noise grid
"""
import argparse
import datetime
import json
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


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.curriculum_lambda_profile import BUILD_PAINTER, run_overrides  # noqa: E402
from factory import build_datasets, build_model  # noqa: E402


def cells_of(ds, n: int, painter, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(n*81, D) clean cells in the painter's model range, their digits (n*81,) and given flags (n*81,)."""
    ds._rng = np.random.default_rng(seed)
    xs, ys, gs = [], [], []
    for i in range(n):
        s = ds[i]
        img = painter.to_model_range(s.images.unsqueeze(0))  # (1, C, H, W)
        _, c, h, w = img.shape
        assert h == w and h % 9 == 0, img.shape
        cs = h // 9
        cells = img.unfold(2, cs, cs).unfold(3, cs, cs)  # (1, C, 9, 9, cs, cs)
        xs.append(cells.permute(0, 2, 3, 1, 4, 5).reshape(81, c * cs * cs))
        ys.append(s.solution.view(81))
        gs.append(s.solution_mask.view(81).bool())
    return torch.cat(xs), torch.cat(ys), torch.cat(gs)


def readability(
    fit_x: torch.Tensor, fit_y: torch.Tensor, test_x: torch.Tensor, test_y: torch.Tensor, test_g: torch.Tensor,
    levels: np.ndarray, noise_scale: float, draws: int, seed: int,
) -> list[dict]:
    """Per noise level: accuracy of the Gaussian linear reader on all / given / blank test cells."""
    classes = torch.unique(fit_y)
    mu = torch.stack([fit_x[fit_y == k].mean(0) for k in classes])  # (K, D)
    resid = fit_x - mu[torch.searchsorted(classes, fit_y)]
    d = fit_x.shape[1]
    s_w = resid.T @ resid / (len(fit_x) - len(classes)) + 1e-4 * torch.eye(d, device=fit_x.device, dtype=fit_x.dtype)
    gen = torch.Generator(device=fit_x.device).manual_seed(seed)
    rows = []
    for n in levels:
        t = 1.0 - n / 100.0
        sigma = (1.0 - t) * noise_scale
        if t <= 0:  # pure noise: no signal, chance
            acc = torch.full((len(test_x),), 1.0 / len(classes), device=fit_x.device, dtype=fit_x.dtype)
        else:
            cov = t * t * s_w + sigma * sigma * torch.eye(d, device=fit_x.device, dtype=fit_x.dtype)
            w = torch.linalg.solve(cov, (t * mu).T)  # (D, K)
            b = -0.5 * ((t * mu).T * w).sum(0)  # (K,)
            acc = torch.zeros(len(test_x), device=fit_x.device, dtype=fit_x.dtype)
            for _ in range(draws):
                x = t * test_x + sigma * torch.randn(test_x.shape, generator=gen, device=fit_x.device, dtype=fit_x.dtype)
                pred = classes[(x @ w + b).argmax(1)]
                acc += (pred == test_y).to(acc.dtype) / draws
        rows.append({"noise": float(n), "acc": acc.mean().item(), "acc_given": acc[test_g].mean().item(),
                     "acc_blank": acc[~test_g].mean().item()})
        print(f"  noise {n:5.1f}: all {rows[-1]['acc']:.3f}  given {rows[-1]['acc_given']:.3f}  "
              f"blank {rows[-1]['acc_blank']:.3f}")
    return rows


def cnn_readability(
    fit_x: torch.Tensor, fit_y: torch.Tensor, test_x: torch.Tensor, test_y: torch.Tensor, test_g: torch.Tensor,
    levels: np.ndarray, noise_scale: float, draws: int, seed: int, steps: int,
) -> list[dict]:
    """Per noise level: accuracy of a noise-conditional CNN reader on all / given / blank test cells."""
    torch.manual_seed(seed)
    cs = int(round(fit_x.shape[1] ** 0.5))
    assert cs * cs == fit_x.shape[1], fit_x.shape
    net = torch.nn.Sequential(
        torch.nn.Conv2d(2, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(32, 64, 3, stride=2, padding=1),
        torch.nn.ReLU(), torch.nn.Conv2d(64, 64, 3, stride=2, padding=1), torch.nn.ReLU(), torch.nn.Flatten(),
        torch.nn.Linear(64 * (cs // 4) ** 2, 128), torch.nn.ReLU(), torch.nn.Linear(128, int(fit_y.max()) + 1),
    ).to(fit_x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)

    def noisy(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1)
        xn = t * x + (1 - t) * noise_scale * torch.randn_like(x)
        return torch.stack([xn.view(-1, cs, cs), t.view(-1, 1, 1).expand(-1, cs, cs)], 1)

    fx, tx = fit_x.float(), test_x.float()
    for i in range(steps):
        idx = torch.randint(0, len(fx), (1024,), device=fx.device)
        t = 1.0 - torch.rand(1024, device=fx.device)  # noise level ~ U[0, 100]
        loss = torch.nn.functional.cross_entropy(net(noisy(fx[idx], t)), fit_y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 1000 == 0 or i == steps - 1:
            print(f"  cnn step {i}: loss {loss.item():.3f}")
    net.eval()
    rows = []
    with torch.no_grad():
        for n in levels:
            acc = torch.zeros(len(tx), device=tx.device)
            for _ in range(draws):
                t = torch.full((len(tx),), 1.0 - n / 100.0, device=tx.device)
                pred = torch.cat([net(noisy(xb, tb)).argmax(1) for xb, tb in zip(tx.split(8192), t.split(8192))])
                acc += (pred == test_y).float() / draws
            rows.append({"noise": float(n), "acc": acc.mean().item(), "acc_given": acc[test_g].mean().item(),
                         "acc_blank": acc[~test_g].mean().item()})
            print(f"  noise {n:5.1f}: all {rows[-1]['acc']:.3f}  given {rows[-1]['acc_given']:.3f}  "
                  f"blank {rows[-1]['acc_blank']:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mnist_thinker_p16_cond_act_cur30000", help="wcss_mmdit.sh run (data, painter)")
    ap.add_argument("--n-fit", type=int, default=2000, help="training puzzles for the reader (81 cells each)")
    ap.add_argument("--n-test", type=int, default=500, help="val puzzles")
    ap.add_argument("--draws", type=int, default=4, help="noise draws per test cell and level")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cnn-steps", type=int, default=6000, help="CNN reader training steps (batch 1024)")
    ap.add_argument("--out", default=None, help="default results/digit_readability_by_noise/<timestamp>")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_fit, args.n_test, args.draws, args.cnn_steps = 64, 16, 1, 20
    levels = np.arange(0, 101, 25 if args.smoke else 2.5)
    dev = torch.device("cuda")
    out = Path(args.out or f"results/digit_readability_by_noise/{datetime.datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=False)
    overrides = run_overrides(args.run) + [f"painter.checkpoint={BUILD_PAINTER}", "train.compile=false",
                                           "run.wandb_project=null"]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], capture_output=True, text=True).stdout.strip())
    meta = {"command": " ".join(sys.argv), "args": vars(args), "overrides": overrides, "git_sha": sha, "dirty": dirty,
            "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(dev),
            "started": datetime.datetime.now().isoformat(timespec="seconds")}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"out: {out}")

    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    painter = build_model(cfg, instantiate(cfg.diffusion)).painter
    assert painter.objective == "flow", painter.objective
    noise_scale, t_mean, t_std = float(painter.noise_scale), painter.t_logit_mean, painter.t_logit_std
    print(f"painter: noise_scale {noise_scale}, training t ~ logit-normal({t_mean}, {t_std})")
    train_ds, val_ds = build_datasets(cfg)
    fit_x, fit_y, _ = cells_of(train_ds, args.n_fit, painter, args.seed)
    test_x, test_y, test_g = cells_of(val_ds, args.n_test, painter, args.seed + 1)
    print(f"cells: fit {tuple(fit_x.shape)}, test {tuple(test_x.shape)} {test_x.dtype}, digits "
          f"{torch.unique(fit_y).tolist()}, given fraction {test_g.float().mean():.3f}, "
          f"pixel range [{fit_x.min():.2f}, {fit_x.max():.2f}]")
    fit_x, fit_y = fit_x.to(dev, torch.float64), fit_y.to(dev)
    test_x, test_y, test_g = test_x.to(dev, torch.float64), test_y.to(dev), test_g.to(dev)
    print("linear reader:")
    lin_rows = readability(fit_x, fit_y, test_x, test_y, test_g, levels, noise_scale, args.draws, args.seed)
    print("CNN reader:")
    rows = cnn_readability(fit_x, fit_y, test_x, test_y, test_g, levels, noise_scale, args.draws, args.seed,
                           args.cnn_steps)

    # F(lam) over the painter's training t draw, r (the CNN reader's) interpolated linearly between noise levels
    r = np.array([row["acc"] for row in rows])
    r_lin = np.array([row["acc"] for row in lin_rows])
    t = torch.sigmoid(torch.randn(200_000, generator=torch.Generator().manual_seed(args.seed)) * t_std + t_mean)
    noise = 100.0 * (1.0 - t.clamp(1e-5, 1 - 1e-5).numpy())
    lam_fine = np.linspace(0.0, 1.0, 1001)
    f_fine = np.array([np.interp(lam * noise, levels, r).mean() for lam in lam_fine])
    rise = float(np.max(np.diff(f_fine)))  # r is measured with noise, so F may rise by a hair at low lam
    print(f"F(lam) max rise between neighbours: {rise:.5f}")
    assert rise < 0.005, "F(lam) should not increase with lam"
    f_mono = np.minimum.accumulate(f_fine)
    u = np.linspace(0.0, 1.0, 21)
    targets = f_mono[0] - u * (f_mono[0] - f_mono[-1])
    knots = np.interp(-targets, -f_mono, lam_fine)  # F decreasing: interpolate on -F
    knots[0], knots[-1] = 0.0, 1.0
    lam_grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    f_grid = np.interp(lam_grid, lam_fine, f_fine)
    f_lin = np.array([np.interp(lam * noise, levels, r_lin).mean() for lam in lam_grid])
    result = {"readability": rows, "readability_linear": lin_rows, "F_linear": f_lin.tolist(), "F": [{"lam": float(a), "F": float(b)} for a, b in zip(lam_grid, f_grid)],
              "schedule_knots": [round(float(k), 4) for k in knots], "noise_scale": noise_scale,
              "t_logit": [t_mean, t_std], "noise_quantiles": {q: float(np.quantile(noise, q)) for q in (.1, .25, .5, .75, .9)}}
    (out / "results.json").write_text(json.dumps(result, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(levels, r, label="CNN reader")
    ax[0].plot(levels, r_lin, "--", label="linear reader")
    ax[0].axhline(1 / 9, color="gray", lw=0.5)
    ax[0].hist(noise, bins=50, density=True, alpha=0.3, weights=np.full(len(noise), 30.0), label="training noise (scaled)")
    ax[0].set(xlabel="noise level 100(1-t)", ylabel="cell readability r(n)", title="digit readability")
    ax[0].legend()
    ax[1].plot(lam_fine, f_fine, label="CNN reader")
    ax[1].plot(lam_grid, f_lin, "--", label="linear reader")
    ax[1].legend()
    ax[1].set(xlabel="lam", ylabel="copyable fraction F(lam)", title="E_t r(100 lam (1-t))")
    ax[2].plot(u, knots, "o-", label="F-matched")
    ax[2].plot(u, u, ":", label="linear")
    ax[2].set(xlabel="step / ramp steps", ylabel="lam", title="schedule")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out / "readability.png", dpi=120)

    lines = [
        "# Digit readability vs noise, and the F-matched curriculum schedule", "",
        f"`{meta['command']}` ({args.n_fit} fit / {args.n_test} test puzzles, {args.draws} noise draws, seed "
        f"{args.seed}). Readers (see the script's docstring): a noise-conditional CNN ({args.cnn_steps} steps; F and "
        f"the schedule use it) and a linear Gaussian classifier per cell. Training t ~ logit-normal({t_mean}, {t_std}): noise "
        f"quantiles 10/25/50/75/90% = " + " / ".join(f"{v:.0f}" for v in result["noise_quantiles"].values()) + ".",
        "", "![readability](readability.png)", "", "**r(n)**", "",
        "| noise | CNN all | CNN given | CNN blank | linear all |", "|---|---|---|---|---|",
    ]
    lines += [f"| {row['noise']:.1f} | {row['acc']:.3f} | {row['acc_given']:.3f} | {row['acc_blank']:.3f} | "
              f"{lin['acc']:.3f} |" for row, lin in zip(rows, lin_rows)]
    lines += ["", "**F(lam)** (copyable fraction under the training t draw)", "", "| lam | F (CNN) | F (linear) |",
              "|---|---|---|"]
    lines += [f"| {a:.2f} | {b:.3f} | {c:.3f} |" for a, b, c in zip(lam_grid, f_grid, f_lin)]
    lines += ["", "**F-matched schedule** lam at step / ramp = 0, 0.05, ..., 1:", "",
              "`" + " ".join(f"{k:.3f}" for k in knots) + "`"]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"\nF(lam): " + " ".join(f"{a:.2f}:{b:.3f}" for a, b in zip(lam_grid, f_grid)))
    print("knots: " + " ".join(f"{k:.3f}" for k in knots))
    print(f"wrote {out}/results.md")


if __name__ == "__main__":
    main()
