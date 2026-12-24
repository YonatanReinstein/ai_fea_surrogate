"""Score trained layouts of training/sweep_levels.py on every validation design.

    python -m training.score_levels NAME ...

Apart from the training jobs: it reads 87 GB, which takes hours on some nodes."""
import sys

from training import train_dsig as T
from training.eval_dsig import evaluate
from training.sweep_levels import LAYOUTS

for name in sys.argv[1:]:
    T.STRIDES, T.DIMS = LAYOUTS[name.removesuffix("_30k").removesuffix("_full")]
    evaluate(f"training/runs/{name}")
