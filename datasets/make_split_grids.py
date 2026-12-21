"""Random train / validation split of a built dataset, fixed by the seed.

Every design index gets one uniform number from the seed; a design is validation when its
number is below the share. So the split does not depend on build order or on which designs
the stress screen dropped.   python -m datasets.make_split_grids DATASET_DIR [seed=42] [share=0.12]
"""
import json
import os
import sys

import numpy as np

root = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.12
n = json.load(open(f"{root}/config.json"))["num_designs"]
r = np.random.default_rng([seed, 777]).random(n)
ids = sorted(int(f[:5]) for f in os.listdir(f"{root}/compact") if f.endswith(".npz") and f[:5].isdigit())
sp = {"val": [i for i in ids if r[i] < share], "train": [i for i in ids if r[i] >= share],
      "seed": seed, "val_share": share, "ks_max_mpa": 800.0, "available": len(ids)}
json.dump(sp, open(f"{root}/split.json", "w"))
print(f"{len(sp['train'])} train / {len(sp['val'])} val -> {root}/split.json")
