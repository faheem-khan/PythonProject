"""Turn results/results.json into the tables (Markdown and LaTeX) and figures of the paper.

Usage: python scripts/make_report.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import ALPHAS, DATA, FIGURES, RESULTS, ROOT  # noqa: E402
from airfoil.data import Scaler, align, load_data, load_naca0012, split_rows  # noqa: E402
from airfoil.runs import TRAIN_NOISE  # noqa: E402

COLOUR = {"mlp": "#257de0", "cnn": "#f47230"}
LABEL = {"mlp": "MLP", "cnn": "1D-CNN"}
# Benchmark Tables 2 and 3. The RMSE columns there are square roots of the RMSE, so they are squared here.
PAPER = {False: (0.17775 ** 2, 0.02112, 0.99669, 0.04268 ** 2, 0.00081, 0.98989),
         True: (0.18168 ** 2, 0.02209, 0.99655, 0.04830 ** 2, 0.00112, 0.98294)}
# Benchmark Section 3.4 (Figs. 19 and 20), as printed there: C_L RMSE, C_D RMSE and C_D R2 against XFOIL, then against CFD
PAPER_NACA = {False: ("0.030", "0.002", "0.973", "0.065", "0.004", "0.810"),
              True: ("0.025", "0.002", "0.990", "0.060", "0.004", "0.826")}
DATASET = {False: "Real", True: "Real+GAN"}

RUNS = json.loads((RESULTS / "results.json").read_text())


def select(**wanted) -> list[dict]:
    return [r for r in RUNS if all(r[k] == v for k, v in wanted.items())]


def get(run: dict, path: str) -> float:
    for key in path.split("/"):
        run = run[key]
    return run


def cell(runs: list[dict], path: str, digits: int) -> str:
    """Mean and sample standard deviation over the seeds."""
    v = [get(r, path) for r in runs]
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{np.mean(v):.{digits}f} ± {np.std(v, ddof=1):.{digits}f}"


def reproduction() -> tuple[list, list]:
    head = ["Data", "Source", "C_L RMSE", "C_L MAE", "C_L R2", "C_D RMSE", "C_D MAE", "C_D R2"]
    rows = []
    for syn in (False, True):
        p = PAPER[syn]
        rows.append([DATASET[syn], "Paper", *[f"{v:.{d}f}" for v, d in zip(p, (4, 4, 4, 5, 5, 4))]])
        for m in ("mlp", "cnn"):
            r = select(synthetic=syn, protocol="random", model=m)
            rows.append([DATASET[syn], f"{LABEL[m]} (mine)", cell(r, "test/CL/RMSE", 4), cell(r, "test/CL/MAE", 4),
                         cell(r, "test/CL/R2", 4), cell(r, "test/CD/RMSE", 5), cell(r, "test/CD/MAE", 5),
                         cell(r, "test/CD/R2", 4)])
    return head, rows


def variants():
    """(data, training label, scaling, model, runs) for every setting tested on unseen airfoils."""
    for syn, scaling, noise in ((False, "feature", 0.0), (True, "feature", 0.0), (True, "channel", 0.0),
                                (True, "feature", TRAIN_NOISE)):
        for m in ("mlp", "cnn"):
            yield (DATASET[syn], "noise" if noise else "clean", scaling, LABEL[m],
                   select(synthetic=syn, protocol="airfoil", scaling=scaling, noise=noise, model=m))


def table(columns: list[tuple[str, str, int]]) -> tuple[list, list]:
    head = ["Data", "Training", "Scaling", "Model"] + [c[0] for c in columns]
    return head, [[d, t, s, m] + [cell(r, path, digits) for _, path, digits in columns] for d, t, s, m, r in variants()]


def unseen():
    return table([("C_L RMSE", "test/CL/RMSE", 4), ("C_L R2", "test/CL/R2", 3), ("C_D RMSE", "test/CD/RMSE", 5),
                  ("C_D R2", "test/CD/R2", 3), ("C_D R2, plausible rows", "test_plausible/CD/R2", 3),
                  ("C_D RMSE without sc1095r8", "test_without_odd/CD/RMSE", 5)])


def typical():
    return table([("C_L median", "median_airfoil_rmse/CL", 4), ("C_L 95th pct.", "p95_airfoil_rmse/CL", 4),
                  ("C_L worst", "worst_airfoil/CL_RMSE", 2), ("C_D median", "median_airfoil_rmse/CD", 5),
                  ("C_D 95th pct.", "p95_airfoil_rmse/CD", 5)])


def naca():
    return table([("C_L RMSE XFOIL", "naca_vs_xfoil/CL/RMSE", 4), ("C_D RMSE XFOIL", "naca_vs_xfoil/CD/RMSE", 5),
                  ("C_D R2 XFOIL", "naca_vs_xfoil/CD/R2", 3), ("C_D RMSE CFD", "naca_vs_cfd/CD/RMSE", 5),
                  ("C_D R2 CFD", "naca_vs_cfd/CD/R2", 3)])


def naca_reproduction() -> tuple[list, list]:
    """NACA 0012 with the benchmark's own setup (row split, one seed) next to the paper's numbers."""
    head = ["Data", "Source", "C_L RMSE XFOIL", "C_D RMSE XFOIL", "C_D R2 XFOIL", "C_L RMSE CFD", "C_D RMSE CFD", "C_D R2 CFD"]
    rows = []
    for syn in (False, True):
        rows.append([DATASET[syn], "Paper", *PAPER_NACA[syn]])
        for m in ("mlp", "cnn"):
            r = select(synthetic=syn, protocol="random", model=m)
            rows.append([DATASET[syn], f"{LABEL[m]} (mine)", cell(r, "naca_vs_xfoil/CL/RMSE", 3),
                         cell(r, "naca_vs_xfoil/CD/RMSE", 4), cell(r, "naca_vs_xfoil/CD/R2", 3),
                         cell(r, "naca_vs_cfd/CL/RMSE", 3), cell(r, "naca_vs_cfd/CD/RMSE", 4),
                         cell(r, "naca_vs_cfd/CD/R2", 3)])
    return head, rows


def paired():
    """1D-CNN minus MLP on the same seed (same split), so split difficulty cancels out."""
    head = ["Data", "Training", "Scaling", "Test C_L RMSE", "Test C_D RMSE", "NACA C_L RMSE", "NACA C_D RMSE"]
    settings = list(variants())
    rows = []
    for (d, t, s, _, mlp), (_, _, _, _, cnn) in zip(settings[::2], settings[1::2]):
        row = [d, t, s]
        for path, digits in (("test/CL/RMSE", 4), ("test/CD/RMSE", 5), ("naca_vs_xfoil/CL/RMSE", 4),
                             ("naca_vs_xfoil/CD/RMSE", 5)):
            by_seed = {r["seed"]: get(r, path) for r in mlp}
            diff = [get(r, path) - by_seed[r["seed"]] for r in cnn if r["seed"] in by_seed]
            row.append(f"{np.median(diff):+.{digits}f} ({sum(x < 0 for x in diff)} of {len(diff)})")
        rows.append(row)
    return head, rows


def noise():
    head = ["Noise (chords)", "Training", "Scaling", "Model", "Test C_L RMSE", "Test C_D RMSE",
            "NACA C_D R2, one copy", "NACA C_D R2, mean of 200"]
    rows = []
    for d, t, s, m, r in variants():
        if d != DATASET[True]:
            continue
        rows.append(["0", t, s, m, cell(r, "test/CL/RMSE", 4), cell(r, "test/CD/RMSE", 5),
                     cell(r, "naca_vs_xfoil/CD/R2", 3), "same"])
        for level in r[0]["noisy"]:
            rows.append([level, t, s, m, cell(r, f"noisy/{level}/test/CL/RMSE", 4),
                         cell(r, f"noisy/{level}/test/CD/RMSE", 5), cell(r, f"noisy/{level}/naca_single/CD/R2", 3),
                         cell(r, f"noisy/{level}/naca_averaged_vs_xfoil/CD/R2", 3)])
    return head, rows


def per_seed() -> tuple[list, list]:
    """Benchmark setup on unseen airfoils, one row per split."""
    head = ["Data", "Seed", "sc1095r8 is in", "Its largest input", "Best epoch", "C_D median", "C_D RMSE", "C_D RMSE without sc1095r8",
            "NACA C_D R2"]
    rows = []
    for syn in (False, True):
        pairs = [sorted(select(synthetic=syn, protocol="airfoil", scaling="feature", noise=0.0, model=m), key=lambda r: r["seed"])
                 for m in ("mlp", "cnn")]
        for pair in zip(*pairs):
            both = [" / ".join(f"{get(r, path):.{d}f}" for r in pair) for path, d in (
                ("best_epoch", 0), ("median_airfoil_rmse/CD", 5), ("test/CD/RMSE", 5), ("test_without_odd/CD/RMSE", 5),
                ("naca_vs_xfoil/CD/R2", 3))]
            rows.append([DATASET[syn], str(pair[0]["seed"]), pair[0]["odd_airfoil_in"][0],
                         f"{pair[0]['odd_airfoil_max_input']:.0f}", *both])
    return head, rows


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """RMS point distance between every outline in a and every outline in b, after aligning both."""
    a, b = (align(s).reshape(len(s), -1) for s in (a, b))
    square = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(square, 0) / 201)


def similarity() -> tuple[list, list]:
    """How close each test airfoil is to its nearest training airfoil."""
    head = ["Data", "Seed", "Within 0.001 chords", "Within 0.002 chords", "Smallest standard deviation of an x coordinate"]
    rows = []
    for syn in (False, True):
        data = load_data(syn)
        for seed in range(5):
            train, _, test = split_rows(data, "airfoil", seed)
            near = distances(data.shapes[np.unique(data.airfoil[test])], data.shapes[np.unique(data.airfoil[train])]).min(1)
            rows.append([DATASET[syn], str(seed), f"{(near < 1e-3).mean():.1%}", f"{(near < 2e-3).mean():.1%}",
                         f"{Scaler(data, train, 'feature').shape_std[:, 0].min():.1e}"])
    return head, rows


def generated_distance() -> tuple[float, float]:
    """Smallest distance from a generated airfoil to a real one, and to NACA0012."""
    data = load_data(True)
    generated = np.char.startswith(data.names.astype(str), "gen_")
    return (distances(data.shapes[generated], data.shapes[~generated]).min(),
            distances(data.shapes[generated], load_naca0012()[None]).min())


def before_after() -> tuple[list, list]:
    """The same settings trained on the first labels and on the corrected ones."""
    old_runs = json.loads((RESULTS / "before" / "results.json").read_text())
    head = ["Data", "Training", "Scaling", "Model", "Labels", "C_D RMSE", "C_D median", "C_L median", "NACA C_D R2"]
    rows = []
    for d, t, s, m, new in variants():
        names = {r["name"] for r in new}
        for label, runs in (("first", [r for r in old_runs if r["name"] in names]), ("corrected", new)):
            rows.append([d, t, s, m, label, cell(runs, "test/CD/RMSE", 5), cell(runs, "median_airfoil_rmse/CD", 5),
                         cell(runs, "median_airfoil_rmse/CL", 4), cell(runs, "naca_vs_xfoil/CD/R2", 3)])
    return head, rows


def latex(head: list, rows: list) -> str:
    """A booktabs table body; a rule separates blocks whose first cell changes."""
    def tex(text: str) -> str:
        for a, b in (("C_L", r"$C_L$"), ("C_D", r"$C_D$"), ("R2", "$R^2$"), (" ± ", r"\,$\pm$\,")):
            text = text.replace(a, b)
        return "$-$" + text[1:] if text.startswith("-") else text

    lines = [r"\begin{tabular}{@{}l" + "l" * (len(head) - 1) + "@{}}", r"\toprule",
             " & ".join(map(tex, head)) + r" \\", r"\midrule"]
    previous = None
    for first, *rest in rows:
        if previous is not None and first != previous:
            lines.append(r"\midrule")
        lines.append(" & ".join(tex(c) for c in ["" if first == previous else first, *rest]) + r" \\")
        previous = first
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def paper_tables() -> dict[str, tuple[list, list]]:
    """Shorter versions of the tables, for the two-column paper."""
    name = {("clean", "feature"): "Benchmark", ("clean", "channel"): "Per-channel", ("noise", "feature"): "Noisy training"}
    settings = [((d + ", " + name[t, s].lower()) if d == DATASET[True] else d, m, r) for d, t, s, m, r in variants()]
    levels = ["0", *RUNS[0]["noisy"]]
    return {
        "reproduction": (["Data", "Network", "C_L RMSE", "C_L MAE", "C_L R2", "C_D RMSE", "C_D MAE", "C_D R2"],
                         [[r[0], r[1].replace("Paper", r"MLP, from \cite{berger2026}").replace("(mine)", "(this work)"),
                           *r[2:]] for r in reproduction()[1]]),
        "unseen": (["Setup", "Network", "C_L RMSE", "C_D RMSE", "C_D RMSE w/o", "C_D R2", "C_L median", "C_D median"],
                   [[d, m, cell(r, "test/CL/RMSE", 4), cell(r, "test/CD/RMSE", 5),
                     cell(r, "test_without_odd/CD/RMSE", 5), cell(r, "test/CD/R2", 3), cell(r, "median_airfoil_rmse/CL", 4), cell(r, "median_airfoil_rmse/CD", 5)] for d, m, r in settings]),
        "naca": (["Setup", "Network", "C_L RMSE", "C_D RMSE", "C_D R2", "C_D RMSE", "C_D R2"],
                 [[d, m, cell(r, "naca_vs_xfoil/CL/RMSE", 4), cell(r, "naca_vs_xfoil/CD/RMSE", 5),
                   cell(r, "naca_vs_xfoil/CD/R2", 3), cell(r, "naca_vs_cfd/CD/RMSE", 5),
                   cell(r, "naca_vs_cfd/CD/R2", 3)] for d, m, r in settings]),
        "noise": (["Setup", "Network", "Clean", *(f"$\\sigma={x}$" for x in levels[1:])],
                  [[d.split(", ")[1].capitalize(), m] + [
                      cell(r, "test/CD/RMSE" if x == "0" else f"noisy/{x}/test/CD/RMSE", 4) for x in levels]
                   for d, m, r in settings if d != DATASET[False]]),
    }


def markdown(head: list, rows: list) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows)


def style(ax) -> None:
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure_naca() -> None:
    xfoil = np.loadtxt(DATA / "naca0012_xfoil_Re500000.csv", delimiter=",", skiprows=1)
    cfd = np.loadtxt(DATA / "cfd_naca0012_digitized.csv", delimiter=",", skiprows=1)
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True)
    for k, ax in enumerate(axes):
        for m in ("mlp", "cnn"):
            p = np.array([r["naca_pred"] for r in select(synthetic=True, protocol="airfoil", scaling="feature",
                                                         noise=0.0, model=m)])[:, :, k]
            ax.fill_between(ALPHAS, p.min(0), p.max(0), color=COLOUR[m], alpha=0.2, lw=0)
            ax.plot(ALPHAS, p.mean(0), color=COLOUR[m], lw=1.6, label=LABEL[m])
        ax.plot(xfoil[:, 0], xfoil[:, k + 1], "o", ms=3.5, mfc="white", mec="#191919", label="XFOIL")
        ax.plot(cfd[:, 0], cfd[:, k + 1], "x", ms=4, color="#666666", label="CFD (read from [1])")
        ax.set_ylabel(("$C_L$", "$C_D$")[k])
        style(ax)
    axes[1].set_xlabel("Angle of attack (degrees)")
    axes[0].legend(frameon=False)
    fig.savefig(FIGURES / "naca0012.pdf")
    fig.savefig(FIGURES / "naca0012.png", dpi=200)


def figure_naca_reproduction() -> None:
    """The benchmark's Figs. 17 and 18, redrawn: its MLP and row split, with and without generated airfoils."""
    xfoil = np.loadtxt(DATA / "naca0012_xfoil_Re500000.csv", delimiter=",", skiprows=1)
    cfd = np.loadtxt(DATA / "cfd_naca0012_digitized.csv", delimiter=",", skiprows=1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for k, ax in enumerate(axes):
        for syn, colour in ((False, "#00b894"), (True, COLOUR["mlp"])):
            run = select(synthetic=syn, protocol="random", model="mlp")[0]
            ax.plot(ALPHAS, np.array(run["naca_pred"])[:, k], color=colour, lw=1.6, label=f"MLP, {DATASET[syn].lower().replace('gan', 'GAN')}")
        ax.plot(xfoil[:, 0], xfoil[:, k + 1], "o", ms=3.5, mfc="white", mec="#191919", label="XFOIL")
        ax.plot(cfd[:, 0], cfd[:, k + 1], "x", ms=4, color="#666666", label="CFD (read from the paper)")
        ax.set(xlabel="Angle of attack (degrees)", ylabel=("$C_L$", "$C_D$")[k])
        style(ax)
    axes[0].legend(frameon=False)
    fig.savefig(FIGURES / "naca0012_reproduction.pdf")
    fig.savefig(FIGURES / "naca0012_reproduction.png", dpi=200)


def figure_noise() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True)
    for k, (ax, c) in enumerate(zip(axes, ("CL", "CD"))):
        for m in ("mlp", "cnn"):
            for train_noise, scaling, line, how in ((0.0, "feature", "-", "benchmark setup"),
                                                    (0.0, "channel", ":", "per-channel scaling"),
                                                    (TRAIN_NOISE, "feature", "--", "trained with noise")):
                runs = select(synthetic=True, protocol="airfoil", scaling=scaling, noise=train_noise, model=m)
                levels = list(runs[0]["noisy"])
                v = np.array([[get(r, f"noisy/{s}/test/{c}/RMSE") for s in levels] for r in runs]).mean(0)
                ax.plot([float(s) for s in levels], v, line, marker="o", ms=4, lw=1.6, color=COLOUR[m],
                        label=f"{LABEL[m]}, {how}")
        ax.set(xscale="log", yscale="log", ylabel=("$C_L$ RMSE", "$C_D$ RMSE")[k])
        style(ax)
    axes[1].set_xlabel("Coordinate noise (standard deviation, chords)")
    axes[0].set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
    axes[1].set_yticks([0.01, 0.02, 0.05, 0.1], ["0.01", "0.02", "0.05", "0.1"])
    for ax in axes:
        ax.minorticks_off()
        ax.set_xticks([1e-4, 3e-4, 1e-3, 3e-3], ["0.0001", "0.0003", "0.001", "0.003"])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False,
               fontsize=6.5, handlelength=4)
    fig.savefig(FIGURES / "noise.pdf")
    fig.savefig(FIGURES / "noise.png", dpi=200)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "figure.constrained_layout.use": True})
    FIGURES.mkdir(exist_ok=True)
    x = RUNS[0]["xfoil_vs_cfd"]
    to_real, to_naca = generated_distance()
    sections = [
        ("Reproduction: benchmark row split, one seed", reproduction(),
         "The paper's printed RMSE values are square roots of the RMSE; they are squared here. "
         "Its C_D MAE for real airfoils is taken from the author's notebook (0.00081; the paper prints 0.000081)."),
        ("Reproduction: NACA0012 at Re = 5e5, benchmark row split, one seed", naca_reproduction(),
         "Paper: Section 3.4. NACA0012 is removed from my training data; the author's code does not remove its copy n0012."),
        ("Unseen airfoils: whole test set", unseen(), "Mean ± standard deviation over 5 seeds. Plausible rows: test rows with C_D of at least the laminar "
         "flat-plate friction drag; lower values are likely false XFOIL convergences."),
        ("1D-CNN minus MLP, same seed", paired(),
         "Median difference over the seeds; in brackets, how many seeds favour the 1D-CNN. Negative is better."),
        ("Unseen airfoils, benchmark setup, seed by seed", per_seed(),
         "Each pair is MLP / 1D-CNN. sc1095r8 is one airfoil whose x coordinates lie far from all others after per-feature "
         "scaling (largest input, in standard deviations, when it is not used for training). In the validation set it makes the "
         "training stop early; in the test set it dominates the RMSE."),
        ("Unseen airfoils: error per airfoil", typical(), "RMSE worked out for each test airfoil, then summarised."),
        ("NACA0012 at Re = 5e5, removed from training", naca(),
         f"XFOIL itself against CFD: C_D RMSE {x['CD']['RMSE']:.5f}, R2 {x['CD']['R2']:.3f}."),
        ("Coordinate noise at prediction time", noise(), "Real+GAN data, unseen airfoils."),
        ("How close unseen airfoils are to the training airfoils", similarity(),
         "Share of test airfoils that have a training airfoil this close (RMS distance after aligning nose and tail). Pairs "
         "within 0.0005 chords are kept on one side of the split. The VAE-GAN that made the generated airfoils was trained on "
         f"the real ones, also on later test airfoils. Its nearest shape is {to_real:.4f} chords from a real airfoil and "
         f"{to_naca:.4f} from NACA0012, so none is a copy."),
        ("Before and after the label correction", before_after(),
         "Unseen airfoils. Each network is scored against the labels it was trained on, and the test airfoils differ, "
         "so small changes mean little. The NACA0012 reference is the same in both."),
    ]
    text = "# Results\n\nMade by `scripts/make_report.py` from `results/results.json`. Do not edit by hand.\n"
    for title, (head, rows), note in sections:
        text += f"\n## {title}\n\n{note}\n\n{markdown(head, rows)}\n"
    text += "\n## Runs\n\n" + markdown(
        ["Run", "Epochs", "Train min", "Test airfoils", "Also in training", "Worst C_L airfoil", "ms per prediction"],
        [[r["name"], str(r["epochs"]), f"{r['train_seconds'] / 60:.1f}", str(r["test_airfoils"]),
          str(r["test_airfoils_in_train"]), f"{r['worst_airfoil']['name']} ({r['worst_airfoil']['CL_RMSE']:.2f})",
          f"{1000 * r['seconds_per_prediction']:.2f}"] for r in RUNS]) + "\n"
    (ROOT / "RESULTS.md").write_text(text, encoding="utf-8")
    (ROOT / "paper").mkdir(exist_ok=True)
    for name, (head, rows) in paper_tables().items():
        (ROOT / "paper" / f"table_{name}.tex").write_text(latex(head, rows), encoding="utf-8")
    figure_naca()
    figure_naca_reproduction()
    figure_noise()
    print("wrote RESULTS.md, figures/ and paper/table_*.tex")
