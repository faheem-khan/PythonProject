# 1D-CNN surrogate for airfoil lift and drag

Python capstone, Track A. This project reproduces the MLP of Berger et al. (2026),
*AI-driven prediction of aerodynamic coefficients using VAE-GAN and MLP models for 2D airfoils*
([doi](https://doi.org/10.1016/j.rineng.2026.109504)), then replaces it with a 1D convolutional
network and tests both with noise on the airfoil coordinates.

- Results: [RESULTS.md](RESULTS.md)
- Paper: handed in separately
- Proposal: [PROPOSAL.md](PROPOSAL.md)
- Python skills profile: to be added

## Run it

Python 3.10 or newer. The same commands work on Windows, Linux and macOS.

```
pip install -r requirements.txt
python -m pytest                      # unit tests, under a minute
python scripts/class_demo.py          # all steps live, about a minute; press Enter between steps
python scripts/demo.py                # both networks on NACA0012, uses the saved models
python scripts/demo.py --noise 0.001  # the same with noisy coordinates
```

On Google Colab, upload the project as `airfoil-1dcnn.zip` and run this in a cell:

```
!unzip -q airfoil-1dcnn.zip
%cd airfoil-1dcnn
!pip install -q -r requirements.txt
!python scripts/class_demo.py --no-pause
```

To rebuild every result from the packed data:

```
python scripts/train_all.py           # 44 runs, about 2.5 hours on 4 CPU cores; finished runs are skipped
python scripts/evaluate_all.py        # writes results/results.json
python scripts/make_report.py         # writes RESULTS.md, figures/ and the paper's tables
python scripts/make_guide_figures.py  # writes figures/guide/, the figures of the project guide
```

Delete `results/runs/` first if you want to retrain from zero.

Training on another computer gives slightly different networks, even with the same seeds. `results/repeat_laptop.csv` holds
the drag scores of a full repeat on a Windows laptop, and `python scripts/make_repeat_table.py` compares it with the first run.
The first run used Python 3.13, torch 2.16.0 and numpy 2.5.5.
`results/new_labels_laptop.csv` holds a third training, for which XFOIL solved the real airfoils again on the laptop. The same
script prints it. The generated airfoils kept their first answers, because only 239 of the needed 300 had enough answers there.

To rebuild the data from XFOIL's raw answers (no XFOIL needed):

```
python scripts/settle_labels.py data/raw/real_outlines.npz data/raw/real_alone.csv data/raw/real_sweep.csv data/raw/real_down.csv real.csv
python scripts/prepare_data.py data/raw/real_outlines.npz real.csv data/real.npz
python scripts/settle_labels.py data/raw/generated_outlines.npz data/raw/generated_alone.csv data/raw/generated_sweep.csv data/raw/generated_down.csv generated.csv
python scripts/prepare_data.py data/raw/generated_outlines.npz generated.csv data/synthetic.npz --draw 300
```

To ask XFOIL again as well (several hours, needs XFOIL 6.99 and `pip install aerosandbox`):

```
python scripts/prepare_outlines.py outlines.npz
python scripts/solve_labels.py outlines.npz alone.csv --way alone
python scripts/solve_labels.py outlines.npz sweep.csv --way sweep
```

Then run `settle_labels.py` on these files; it writes the third answers itself if its `down.csv` does not exist yet.

XFOIL must be on the PATH. On Windows, `set XFOIL_EXE=C:\path\to\xfoil.exe` does the same. Everything
else runs without XFOIL.

## Demo page

Double-click `demo/airfoil_predictor.html`. It opens in a browser and needs no internet, Python or XFOIL. Both networks run
inside the page. Pick a test airfoil, shape one yourself or set a target for lift and drag. XFOIL's stored answers are the circles.

With `demo/live_demo.bat` (or `python demo/live_demo.py`) XFOIL runs live for every shape on the page, also for new designs.
It needs `demo/xfoil/xfoil.exe` ([XFOIL 6.99](https://web.mit.edu/drela/Public/web/xfoil/)), which is not in this repository.

To rebuild it from the trained networks: `python scripts/build_demo_page.py`. The answers for the 403 designs are in
`data/design.npz`. They were made like the training data (needs XFOIL and AeroSandbox):

```
python scripts/prepare_design_shapes.py design_outlines.npz
python scripts/solve_labels.py design_outlines.npz alone.csv --way alone
python scripts/solve_labels.py design_outlines.npz sweep.csv --way sweep
python scripts/settle_labels.py design_outlines.npz alone.csv sweep.csv down.csv design.csv
python scripts/prepare_data.py design_outlines.npz design.csv data/design.npz
```

## Files

| Path | What it holds |
|---|---|
| `airfoil/data.py` | Loads the data, removes NACA0012, groups duplicate shapes, splits and scales |
| `airfoil/models.py` | The MLP and the 1D-CNN |
| `airfoil/train.py` | Training loop, prediction, noisy prediction |
| `airfoil/metrics.py` | RMSE, MAE, R² |
| `airfoil/runs.py` | The list of all 44 runs; saving and loading models |
| `scripts/` | Command-line steps, in the order above |
| `tests/` | pytest suite |
| `demo/` | The offline demo page and its template |
| `data/design.npz` | 403 NACA 4-digit shapes with checked XFOIL answers, only for the demo page |
| `data/real.npz` | 1,933 UIUC/NACA airfoils, 103,684 checked XFOIL samples |
| `data/synthetic.npz` | 300 VAE-GAN airfoils, 16,476 checked XFOIL samples |
| `data/raw/` | All outlines and XFOIL's raw answers, before checking |
| `data/old_labels.npz` | The first XFOIL answers of the real airfoils, with the fault described below. Only for comparison |
| `data/naca0012_*`, `data/cfd_*` | NACA0012 shape, its XFOIL results, and the CFD curve read off the paper's Fig. 18 |
| `results/before/` | Results of the networks trained on the first answers |

Each `.npz` has five arrays: `names` (A), `shapes` (A, 201, 2), `airfoil` (N, shape number of each
sample), `flow` (N, 2: angle in degrees and Reynolds number) and `targets` (N, 2: C_L and C_D).
`old_labels.npz` has no `shapes`.

## How the XFOIL answers were checked

XFOIL (Ncrit 9, Re = 3e5, 5e5 and 8e5, angles -5° to 15°) can settle on a false solution with far too
little drag. The first data set had this fault, because XFOIL carried the false solution on from the
first angle. Now every sample is solved twice, on its own and in a sweep from 0°. Where the drags differ
by more than 5 %, a third solve decides. An answer is kept only if two of the three agree and the drag
is not below that of a laminar flat plate. `python scripts/check_labels.py` compares old and new.

An answer is also dropped if the odd one out of the three gives more drag, because two sweeps can share
the same false solution. Of the first labels, 4,614 of 89,629 (5.1 %) had a drag more than 10 % too low.

The generated airfoils come from a VAE-GAN trained in an earlier reproduction of the same paper. Their XFOIL answers were
checked in the same way. 302 of them have at least 11 checked angles at every Reynolds number; 300 are
drawn from these at random.
