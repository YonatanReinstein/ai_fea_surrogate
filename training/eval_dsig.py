"""Evaluate trained models on every validation design, all load rows.

    python -m training.eval_dsig RUN_DIR[:ckpt.pt] ...      (default last.pt)

Writes RUN_DIR/eval_<ckpt>.json."""
import json
import os
import sys

import torch

from training import train_dsig as T
from training.dsig_data import DsigStatic


def evaluate(run, name="last.pt"):
    dev = torch.device("cuda")
    static = DsigStatic(f"{T.DATA}/compact")
    ck = torch.load(os.path.join(run, name), map_location=dev, weights_only=False)
    model = T.build_model(static).to(dev)
    model.load_state_dict(ck["model"])
    v = T.validate(model, T.val_loader(static, None), T.Batcher(static, ck["stats"], dev), ck["ctrl"])
    json.dump({"epoch": ck["epoch"], "step": ck["step"], **v}, open(os.path.join(run, f"eval_{name[:-3]}.json"), "w"), indent=1)
    print(f"{run}:{name} epoch {ck['epoch']} step {ck['step']}:\n{T.fmt_val(v)}", flush=True)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        run, _, name = r.partition(":")
        evaluate(run, name or "last.pt")
