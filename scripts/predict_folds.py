"""Step 5: the validation predictions of saved fold checkpoints, plain and mirrored.

    python scripts/predict_folds.py models/convnext_tiny_768_tta

For every *_fold<k>_*.pt in the folder, the photographs of fold k (the ones that
checkpoint never trained on) are predicted twice: as is, and as the mean of the
photograph and its mirror image (src/evaluate.py, `tta`). Nothing is trained.

Writes the mirrored predictions as <name>_val.csv into the folder, so that
scripts/oof.py on the folder gives the step's out-of-fold RMSE, and the plain
ones into <folder>/no_tta/. The plain RMSE must match the training run's
(within a few ten-thousandths): that checks that the right checkpoints and
folds were used. Both pooled numbers are printed at the end.
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import pandas as pd
from torch.utils.data import DataLoader

from src.data import TARGET, Photos, assign_folds, cache_path, train_table
from src.evaluate import predict, rmse
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Validation predictions of fold checkpoints, plain and mirrored")
    ap.add_argument("folder", help="the folder holding the four *_fold<k>_*.pt checkpoints")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    cks = sorted(glob.glob(f"{a.folder}/*_fold[0-9]_*.pt"))
    if len(cks) != 4:
        raise SystemExit(f"{len(cks)} fold checkpoints in {a.folder}, expected 4")
    os.makedirs(f"{a.folder}/no_tta", exist_ok=True)

    pooled = {False: [], True: []}
    for ck in cks:
        model, cfg = load_checkpoint(ck)
        k = int(re.search(r"_fold(\d)_", os.path.basename(ck)).group(1))
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        va = df[df["fold"] == k]
        dl = DataLoader(Photos([cache_path(cfg, "train", i) for i in va["image_id"]],
                               size=cfg["data"]["image_size"]),
                        batch_size=a.batch_size, num_workers=a.workers)
        stem = os.path.basename(ck)[:-3]
        ok = va["eval_ok"] == 1
        for tta in (False, True):
            res = va[["image_id", TARGET, "eval_ok", "family"]].assign(
                pred=predict(model, dl, cfg["train"]["amp"], tta=tta))
            res.to_csv(os.path.join(a.folder if tta else f"{a.folder}/no_tta", f"{stem}_val.csv"), index=False)
            pooled[tta].append(res[ok])
            print(f"{stem}: {'mirrored' if tta else 'plain   '} RMSE "
                  f"{rmse(res.loc[ok, TARGET], res.loc[ok, 'pred']):.4f} on {int(ok.sum())} photographs", flush=True)

    for tta in (False, True):
        d = pd.concat(pooled[tta])
        print(f"out-of-fold RMSE, {'mirrored' if tta else 'plain   '}: {rmse(d[TARGET], d['pred']):.4f} "
              f"on {len(d)} photographs")


if __name__ == "__main__":
    main()
