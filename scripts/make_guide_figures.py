"""Draw the explanatory figures of the project guide from the real data and trained networks.

Usage: python scripts/make_guide_figures.py      (writes figures/guide/*.png)
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import ALPHAS, DATA, FIGURES, RESULTS  # noqa: E402
from airfoil.data import Scaler, load_data, load_naca0012, split_rows  # noqa: E402
from airfoil.runs import Run, load_run  # noqa: E402
from airfoil.train import predict  # noqa: E402

OUT = FIGURES / "guide"
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
NETS = (("mlp", "MLP", BLUE), ("cnn", "1D-CNN", ORANGE))


def style(ax) -> None:
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=170, facecolor="white")
    plt.close(fig)


def boxes(ax, items, y: float, width: float, height: float, colour: str, gap: float = 0.35, x0: float = 0.0) -> None:
    """A row of labelled boxes joined by arrows. items = [(title, detail), ...]."""
    for i, (title, detail) in enumerate(items):
        x = x0 + i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=colour + "1f", ec=colour, lw=1.3))
        ax.text(x + width / 2, y + height * 0.70, title, ha="center", va="center", fontsize=9, weight="bold", color=INK)
        ax.text(x + width / 2, y + height * 0.32, detail, ha="center", va="center", fontsize=7.6, color=GREY)
        if i:
            ax.annotate("", (x, y + height / 2), (x - gap, y + height / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    w, h, g = 2.0, 1.0, 0.45
    boxes(ax, [("Airfoil files", "2,174 outlines from\nthe UIUC database"), ("Clean outlines", "201 points each,\nchord 1; 1,940 pass"),
               ("XFOIL", "21 angles × 3 Re, each\nsolved 2 or 3 ways"), ("Packed data", "data/real.npz\ndata/synthetic.npz")], 3.2, w, h, AQUA, g)
    boxes(ax, [("Load and clean", "remove NACA 0012\nairfoil/data.py"), ("Split", "train, validation,\ntest: by airfoil"),
               ("Scale", "mean 0, spread 1\n(train part only)"), ("Train", "MLP and 1D-CNN\nairfoil/train.py")], 1.6, w, h, BLUE, g)
    boxes(ax, [("Trained networks", "44 files in\nresults/runs/"), ("Score", "evaluate_all.py →\nresults/results.json"),
               ("Report", "make_report.py →\nRESULTS.md, figures"), ("Paper and demo", "paper/main.pdf\ndemo.py")], 0.0, w, h, ORANGE, g)
    end, mid = 3 * (w + g) + w / 2, w / 2
    for y in (3.2, 1.6):
        ax.plot([end, end, mid], [y, y - 0.3, y - 0.3], color=GREY, lw=1.2)
        ax.annotate("", (mid, y - 0.6), (mid, y - 0.29), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    for y, text in ((3.2, "Data scripts\n(needs XFOIL)"), (1.6, "scripts/\ntrain_all.py"), (0.0, "Results")):
        ax.text(-0.15, y + h / 2, text, ha="right", va="center", fontsize=8.5, color=INK)
    ax.set(xlim=(-1.6, 4 * w + 3 * g + 0.05), ylim=(-0.1, 4.3))
    ax.axis("off")
    save(fig, "1_pipeline")


def outline() -> None:
    p = load_naca0012()
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 4.8), height_ratios=[1.1, 1])
    c = a.scatter(p[:, 0], p[:, 1], c=np.arange(201), cmap="Blues", vmin=-60, s=14)
    for i, dy in ((0, 0.055), (50, 0.05), (100, 0.07), (150, -0.06)):
        a.annotate(f"point {i}" + (" and 200" if i == 0 else ""), p[i], (p[i, 0] + (0.02 if i == 100 else 0), p[i, 1] + dy),
                   ha="center", fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
    a.set(aspect="equal", ylim=(-0.15, 0.15), xlabel="x (chords)", ylabel="y", title="The 201 points, in stored order")
    fig.colorbar(c, ax=a, label="point number", shrink=0.8)
    b.plot(p[:, 0], color=BLUE, label="x")
    b.plot(p[:, 1], color=ORANGE, label="y")
    b.set(xlabel="point number", ylabel="chords", title="The same outline as the 1D-CNN reads it: two lines")
    b.legend(frameon=False)
    style(b)
    save(fig, "2_outline")


def examples(data) -> None:
    names = ["naca4412", "s1223", "sc1095r8"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), width_ratios=[1.3, 1, 1])
    for name, colour, shift in zip(names, (BLUE, ORANGE, AQUA), (0.3, 0.0, -0.3)):
        k = list(data.names).index(name)
        rows = np.flatnonzero((data.airfoil == k) & (data.flow[:, 1] == 500_000))
        rows = rows[np.argsort(data.flow[rows, 0])]
        axes[0].plot(data.shapes[k, :, 0], data.shapes[k, :, 1] + shift, color=colour, lw=1.5)
        axes[0].text(0.5, shift + 0.13, name, ha="center", fontsize=8.5, color=INK)
        for j in (0, 1):
            axes[j + 1].plot(data.flow[rows, 0], data.targets[rows, j], "o-", ms=3, lw=1.4, color=colour, label=name)
    axes[0].set(aspect="equal", title="Shape", ylim=(-0.5, 0.52))
    axes[0].axis("off")
    for ax, label in zip(axes[1:], ("$C_L$ (lift)", "$C_D$ (drag)")):
        ax.set(xlabel="angle of attack (degrees)", title=label)
        style(ax)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "3_examples")


def storage(data) -> None:
    row = int(np.flatnonzero((data.names[data.airfoil] == "naca4412") & (data.flow[:, 0] == 4) & (data.flow[:, 1] == 5e5))[0])
    a = data.airfoil[row]
    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    ax.text(0, 2.62, f"Sample number {row:,}: one row in three arrays, which points to one shape", fontsize=10, weight="bold")
    boxes(ax, [(f"airfoil[{row}]", f"= {a}\n(shape number)"), (f"names[{a}]", '= "naca4412"'),
               (f"shapes[{a}]", "201 rows of x, y:\n" + "\n".join(f"{x:.4f}  {y:+.4f}" for x, y in data.shapes[a, :2]) + "\n…")],
          1.05, 2.5, 1.35, AQUA, 0.6)
    boxes(ax, [(f"flow[{row}]", f"= [{data.flow[row, 0]:.0f}, {data.flow[row, 1]:.0f}]   angle, Re")], 0.0, 3.4, 0.8, BLUE)
    boxes(ax, [(f"targets[{row}]", f"= [{data.targets[row, 0]:.4f}, {data.targets[row, 1]:.5f}]   C_L, C_D: the right answer")],
          0.0, 4.9, 0.8, ORANGE, x0=3.8)
    ax.set(xlim=(-0.05, 8.8), ylim=(-0.05, 2.85))
    ax.axis("off")
    save(fig, "4_storage")


def splits(data) -> None:
    at_500k = np.bincount(data.airfoil[data.flow[:, 1] == 5e5], minlength=len(data.names))
    chosen = np.flatnonzero(at_500k >= 15)[30:46]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, protocol, title in zip(axes, ("random", "airfoil"), ("Row split (the paper's code)", "Airfoil split (this project)")):
        part = np.empty(len(data), int)
        for k, rows in enumerate(split_rows(data, protocol, 0)):
            part[rows] = k
        grid = np.full((len(chosen), len(ALPHAS)), np.nan)
        for i, a in enumerate(chosen):
            rows = np.flatnonzero((data.airfoil == a) & (data.flow[:, 1] == 5e5))
            grid[i, (data.flow[rows, 0] + 5).astype(int)] = part[rows]
        ax.pcolormesh(np.arange(-5, 17) - 0.5, np.arange(len(chosen) + 1) - 0.5, grid, vmin=0, vmax=2,
                      cmap=ListedColormap([BLUE, AQUA, ORANGE]), edgecolors="white", lw=1.2)
        ax.set(title=title, xlabel="angle of attack (degrees)", xticks=range(-5, 16, 5))
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(chosen)), data.names[chosen], fontsize=7.5)
    axes[0].invert_yaxis()
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, AQUA, ORANGE)] + [plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREY)],
               ["training", "validation", "test", "XFOIL found no answer"], loc="outside lower center", ncols=4, frameon=False)
    save(fig, "5_splits")


def scaling(data) -> None:
    train = split_rows(data, "airfoil", 3)[0]      # a split where the odd airfoil sc1095r8 is not in training
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    s = {m: Scaler(data, train, m) for m in ("feature", "channel")}
    for j, (label, colour) in enumerate((("x", BLUE), ("y", ORANGE))):
        axes[0].plot(s["feature"].shape_std[:, j], color=colour, label=f"{label}, per feature")
        axes[0].plot(s["channel"].shape_std[:, j], "--", color=colour, label=f"{label}, per channel")
    axes[0].set(yscale="log", xlabel="point number", ylabel="spread used for scaling (chords)",
                title="What each coordinate is divided by")
    axes[1].plot(0.001 / s["feature"].shape_std[:, 0], color=BLUE, label="x, per feature")
    axes[1].plot(0.001 / s["feature"].shape_std[:, 1], color=ORANGE, label="y, per feature")
    axes[1].plot(0.001 / s["channel"].shape_std[:, 0], "--", color=BLUE, label="x, per channel")
    axes[1].plot(0.001 / s["channel"].shape_std[:, 1], "--", color=ORANGE, label="y, per channel")
    axes[1].set(yscale="log", xlabel="point number", ylabel="scaled size",
                title="How big a 0.001-chord error looks to the network")
    for ax in axes:
        style(ax)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    save(fig, "6_scaling")


def networks() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 3.7))
    ax.text(0, 3.55, "MLP: every number is mixed with every other from the start", fontsize=10, weight="bold")
    boxes(ax, [("Input", "402 coordinates\n+ angle + Re = 404"), ("Dense + ReLU", "404 → 256"), ("Dense + ReLU", "256 → 256"),
               ("Dense", "256 → 2"), ("Output", "C_L and C_D")], 2.4, 1.62, 0.9, BLUE, 0.32)
    ax.text(0, 1.75, "1D-CNN: neighbouring points are read together first", fontsize=10, weight="bold")
    boxes(ax, [("Input", "201 points × 2"), ("Conv, width 7", "101 × 16"), ("Conv, width 5", "51 × 32"), ("Conv, width 5", "26 × 32 = 832"),
               ("Join", "832 + angle\n+ Re = 834"), ("Dense ×2", "→ 160 → 160"), ("Dense", "→ C_L, C_D")], 0.6, 1.14, 0.9, ORANGE, 0.2)
    ax.annotate("angle, Re", (5.93, 0.6), (5.93, 0.1), ha="center", fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    ax.set(xlim=(-0.05, 9.45), ylim=(0, 3.8))
    ax.axis("off")
    save(fig, "7_networks")


def training() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
    for ax, (net, label, colour) in zip(axes, NETS):
        h = np.array(load_run(Run(net, "feature", True, "airfoil", 0))[2]["history"])
        best = h[:, 2].argmin()
        ax.plot(h[:, 0], h[:, 1], color=GREY, lw=1.3, label="training loss")
        ax.plot(h[:, 0], h[:, 2], color=colour, lw=1.5, label="validation loss")
        ax.plot(h[best, 0], h[best, 2], "o", color=INK, ms=6, label=f"kept: epoch {h[best, 0]:.0f}")
        ax.set(yscale="log", xlabel="epoch", title=f"{label}: stopped after {len(h)} epochs")
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    axes[0].set_ylabel("loss")
    save(fig, "8_training")


def noise() -> None:
    p = load_naca0012()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=True)
    for ax, s in zip(axes, (0.0, 0.001, 0.003)):
        q = p + np.random.default_rng(0).normal(0, s, p.shape)
        ax.plot(p[:, 0], p[:, 1], color="#bbbbbb", lw=1)
        ax.plot(q[:, 0], q[:, 1], "o-", color=BLUE, ms=2.5, lw=0.9)
        ax.set(xlim=(-0.01, 0.3), ylim=(-0.075, 0.075), xlabel="x (chords)", title=f"σ = {s:g}" if s else "clean")
        style(ax)
    axes[0].set_ylabel("y (chords)")
    save(fig, "9_noise_shapes")


def seeds() -> None:
    runs = [r for r in json.loads((RESULTS / "results.json").read_text())
            if r["protocol"] == "airfoil" and r["synthetic"] and r["scaling"] == "feature" and not r["noise"]]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    panels = (("Median drag error per airfoil", lambda r: r["median_airfoil_rmse"]["CD"], "lower is better"),
              ("Drag RMSE, all test samples", lambda r: r["test"]["CD"]["RMSE"], "lower is better"),
              ("NACA 0012 drag R² (XFOIL)", lambda r: r["naca_vs_xfoil"]["CD"]["R2"], "higher is better"))
    for ax, (title, get, hint) in zip(axes, panels):
        v = {net: [get(r) for r in sorted(runs, key=lambda r: r["seed"]) if r["model"] == net] for net, _, _ in NETS}
        for a, b in zip(v["mlp"], v["cnn"]):
            ax.plot([0, 1], [a, b], color="#bbbbbb", lw=1, zorder=1)
        for x, (net, _, colour) in enumerate(NETS):
            ax.scatter([x] * 5, v[net], color=colour, s=30, zorder=2, ec="white")
            ax.plot([x - 0.18, x + 0.18], [np.mean(v[net])] * 2, color=INK, lw=2, zorder=3)
        ax.set_xticks([0, 1], ["MLP", "1D-CNN"])
        ax.set(xlim=(-0.5, 1.5), title=title, xlabel=hint)
        style(ax)
    save(fig, "10_seeds")


def odd_airfoil(data) -> None:
    k = list(data.names).index("sc1095r8")
    rows = np.flatnonzero((data.airfoil == k) & (data.flow[:, 1] == 5e5))
    rows = rows[np.argsort(data.flow[rows, 0])]
    train = split_rows(data, "airfoil", 3)[0]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    z = np.abs(Scaler(data, train, "feature").scale_shapes(data.shapes[k][None])[0])
    axes[0].plot(z[:, 0], color=BLUE, label="x")
    axes[0].plot(z[:, 1], color=ORANGE, label="y")
    axes[0].set(yscale="log", xlabel="point number", ylabel="distance from training mean (spreads)", title="sc1095r8 after per-feature scaling")
    axes[1].plot(data.flow[rows, 0], data.targets[rows, 0], "o", mfc="white", mec=INK, ms=4, label="XFOIL")
    for net, label, colour in NETS:
        model, scaler, _ = load_run(Run(net, "feature", True, "airfoil", 3))
        pred = predict(model, scaler, data.shapes[data.airfoil[rows]], data.flow[rows])
        axes[1].plot(data.flow[rows, 0], pred[:, 0], color=colour, label=label)
    axes[1].set(xlabel="angle of attack (degrees)", ylabel="$C_L$", title="Lift predictions for sc1095r8 (seed 3, unseen)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    save(fig, "11_odd_airfoil")


def label_fault(data) -> None:
    old = np.load(DATA / "old_labels.npz")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for names, airfoil, flow, targets, colour, label in (
            (old["names"], old["airfoil"], old["flow"], old["targets"], ORANGE, "first answers: sweep from -5°"),
            (data.names, data.airfoil, data.flow, data.targets, BLUE, "corrected answers")):
        rows = np.flatnonzero((names[airfoil] == "e387") & (flow[:, 1] == 5e5))
        rows = rows[np.argsort(flow[rows, 0])]
        for j, ax in enumerate(axes):
            ax.plot(flow[rows, 0], targets[rows, j], "o-", ms=3.5, color=colour, label=label)
    for ax, symbol, title in zip(axes, ("$C_L$", "$C_D$"), ("e387: lift was almost right", "e387: drag was far too low")):
        ax.set(xlabel="angle of attack (degrees)", ylabel=symbol, title=title)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "12_label_fault")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "figure.constrained_layout.use": True})
    OUT.mkdir(parents=True, exist_ok=True)
    everything = load_data(include_synthetic=True)
    pipeline()
    outline()
    examples(everything)
    storage(everything)
    splits(everything)
    scaling(everything)
    networks()
    training()
    noise()
    seeds()
    odd_airfoil(everything)
    label_fault(everything)
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}")
