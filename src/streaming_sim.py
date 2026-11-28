"""Streaming simulation: slice the Bronze claims feed into ordered
micro-batches, the way a streaming source (e.g. Auto Loader / Kafka) would
deliver them.

This is a LOCAL SIMULATION of streaming — no real Kafka is involved, and
the code says so. Each batch is written under data/lakehouse/bronze/stream/
and can be consumed one at a time by the incremental loader.

    python -m src.streaming_sim --input data/raw/claims.csv --batches 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/claims.csv")
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--out", default="data/lakehouse/bronze/stream")
    args = parser.parse_args()

    df = pd.read_csv(BASE / args.input, parse_dates=["submitted_date"])
    df = df.sort_values("submitted_date").reset_index(drop=True)
    out = BASE / args.out
    out.mkdir(parents=True, exist_ok=True)
    chunks = [df.iloc[i::args.batches] for i in range(args.batches)]
    # Interleaved slices keep every batch representative across the window.
    for i, chunk in enumerate(chunks):
        path = out / f"batch-{i:04d}.csv"
        chunk.to_csv(path, index=False)
        print(f"batch {i}: {len(chunk):,} rows "
              f"({chunk['submitted_date'].min().date()} .. "
              f"{chunk['submitted_date'].max().date()}) -> {path}")
    print(f"Wrote {args.batches} micro-batches, {len(df):,} rows total "
          f"(local simulation — no real streaming source)")


if __name__ == "__main__":
    main()
