"""Paths and constants shared by the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "results" / "runs"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

N_POINTS = 201                     # surface points per airfoil, trailing edge -> nose -> trailing edge
ALPHAS = list(range(-5, 16))       # angles of attack in degrees
RE_TEST = 500_000                  # Reynolds number of the NACA0012 test
DUPLICATE_RMS = 5e-4               # airfoils closer than this (in chords) count as the same shape

BATCH_SIZE = 64                    # training settings below are the benchmark paper's
LEARNING_RATE = 1e-3
MAX_EPOCHS = 500
PATIENCE = 50
MIN_DELTA = 1e-4
LOSS_WEIGHTS = (1.0, 2.0)          # C_L, C_D
