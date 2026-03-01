#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# Set HF cache env vars *before* importing datasets/huggingface_hub
# to avoid writes to ~/.cache in restricted environments.
_CACHE_DIR = Path(".hf_cache").resolve()
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(_CACHE_DIR / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(_CACHE_DIR / "datasets"))

from datasets import load_dataset


def main() -> None:
    out_dir = Path("external_datasets/sst2")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("glue", "sst2", cache_dir=str(_CACHE_DIR))

    for split in ("train", "validation"):
        df = pd.DataFrame(ds[split])
        # Keep only what we need for clean-utility evaluation
        keep_cols = [c for c in ("sentence", "label", "idx") if c in df.columns]
        df = df[keep_cols]
        df.to_csv(out_dir / f"sst2_{split}.csv", index=False)

    print(f"Wrote: {(out_dir / 'sst2_train.csv').resolve()}")
    print(f"Wrote: {(out_dir / 'sst2_validation.csv').resolve()}")


if __name__ == "__main__":
    main()
