"""Pack two pairs of trained networks, the airfoils and XFOIL's answers into one web page that runs offline.

Usage: python scripts/build_demo_page.py      reads demo/template.html, writes demo/airfoil_predictor.html

The networks are the first of the five trained pairs (seed 0, real and generated airfoils). The real airfoils on the
page are the test airfoils of that pair, so neither network saw them in training. The answers of the shapes under "Design
your own" are in data/design.npz, made by prepare_design_shapes.py, solve_labels.py, settle_labels.py and prepare_data.py.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import ALPHAS, DATA, DUPLICATE_RMS, RE_TEST, ROOT  # noqa: E402
from airfoil.data import align, load_data, load_naca0012, rms_distance, split_rows  # noqa: E402
from airfoil.runs import Run, load_run  # noqa: E402
from airfoil.train import predict  # noqa: E402

REYNOLDS = (300_000, 500_000, 800_000)
NEARLY_IDENTICAL = 3e-3         # RMS distance in chords, 0.3 % of the airfoil's length


def b64(array, kind: str) -> str:
    return base64.b64encode(np.asarray(array).astype(kind).tobytes()).decode()


def pack_network(model: nn.Module, scaler) -> dict:
    layer = lambda m: {"w": b64(m.weight.detach().numpy(), "<f4"), "b": b64(m.bias.detach().numpy(), "<f4")}  # noqa: E731
    return {"conv": [{**layer(m), "in": m.in_channels, "out": m.out_channels, "k": m.kernel_size[0], "stride": m.stride[0],
                      "pad": m.padding[0]} for m in model.modules() if isinstance(m, nn.Conv1d)],
            "lin": [layer(m) for m in model.modules() if isinstance(m, nn.Linear)],
            "sm": b64(scaler.shape_mean, "<f8"), "ss": b64(scaler.shape_std, "<f8"),
            "fm": scaler.flow_mean.tolist(), "fs": scaler.flow_std.tolist(),
            "tm": scaler.target_mean.tolist(), "ts": scaler.target_std.tolist()}


def answer_grid(count: int, airfoil, flow, targets) -> np.ndarray:
    """(count, 3 Reynolds numbers, 21 angles, 2) with NaN where XFOIL has no confirmed answer."""
    grid = np.full((count, len(REYNOLDS), len(ALPHAS), 2), np.nan)
    re = np.array([REYNOLDS.index(int(r)) for r in flow[:, 1]])
    grid[airfoil, re, (flow[:, 0] - ALPHAS[0]).astype(int)] = targets
    return grid


def main() -> None:
    data = load_data(include_synthetic=True)
    train, _, test = split_rows(data, "airfoil", 0)
    real_names = set(np.load(DATA / "real.npz")["names"])
    unseen = [i for i in np.unique(data.airfoil[test]) if data.names[i] in real_names]
    everything = answer_grid(len(data.names), data.airfoil, data.flow, data.targets)

    design = np.load(DATA / "design.npz")
    design_names, shapes = list(design["names"]), design["shapes"]
    designed = answer_grid(len(shapes), design["airfoil"], design["flow"], design["targets"])
    naca0012 = designed[design_names.index("naca0012")]
    stored = np.loadtxt(DATA / "naca0012_xfoil_Re500000.csv", delimiter=",", skiprows=1)[:, 1:3]
    naca0012[REYNOLDS.index(RE_TEST)] = stored              # the answers used in the paper

    trained = data.shapes[np.unique(data.airfoil[train])]
    trained = align(trained)
    nearest = [rms_distance(trained, align(s[None])[0]).min() for s in shapes]
    near = ["This shape was in the training data." if d < DUPLICATE_RMS else
            "The training data has a nearly identical shape." if d < NEARLY_IDENTICAL else
            "A new shape that is not in the training data." for d in nearest]
    notes = ["The paper’s test airfoil, never used in training."] + ["A test airfoil: neither network saw it in training."] * len(unseen)
    notes += ["The paper’s test airfoil, never used in training." if name == "naca0012" else
              note for name, note in zip(design_names, near)]

    nets, wins = {}, 0
    for scaling in ("feature", "channel"):
        errors = {}
        for name in ("mlp", "cnn"):
            model, scaler, _ = load_run(Run(name, scaling, True, "airfoil", 0))
            nets[f"{name}_{scaling}"] = pack_network(model, scaler)
            off = predict(model, scaler, data.shapes[data.airfoil[test]], data.flow[test])[:, 1] - data.targets[test, 1]
            errors[name] = np.array([np.sqrt((off[data.airfoil[test] == i] ** 2).mean()) for i in unseen])
        if scaling == "feature":
            wins = int((errors["cnn"] < errors["mlp"]).sum())

    answers = np.concatenate([naca0012[None], everything[unseen], designed])
    coded = np.where(np.isnan(answers), -1, np.nan_to_num(answers) * (1e4, 1e5)).round()
    page = {"names": ["naca0012", *data.names[unseen].tolist(), *[f"design {n}" for n in design_names]], "real": 1 + len(unseen),
            "notes": notes, "nets": nets, "answers": b64(coded, "<i4"),
            "shapes": b64((np.concatenate([load_naca0012()[None], data.shapes[unseen], shapes]) * 1e6).round(), "<i4")}
    foot = (f"The page uses one of my five trained pairs. In this pair the 1D-CNN has the lower drag error on {wins} of {len(unseen)} real test "
            "airfoils, so on some airfoils the MLP wins. Circles are XFOIL’s checked answers for the clean outline; a gap means its runs did not agree. Target designs are ranked by four networks: both types with both input scalings. In a test with 60 targets, XFOIL confirmed the first design for 38 and at least one of the five for 53.")
    html = (ROOT / "demo" / "template.html").read_text(encoding="utf-8")
    for mark, new in (("/*DATA*/null", json.dumps(page, ensure_ascii=False).replace("</", "<\\/")), ("/*FOOT*/", foot)):
        if html.count(mark) != 1:
            raise RuntimeError(f"demo/template.html must hold {mark} once")
        html = html.replace(mark, new)
    target = ROOT / "demo" / "airfoil_predictor.html"
    target.write_text(html, encoding="utf-8")
    print(f"{target}: {len(unseen)} real test airfoils, {len(shapes)} designs ({sum(d < NEARLY_IDENTICAL for d in nearest)} nearly or exactly in training), {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
