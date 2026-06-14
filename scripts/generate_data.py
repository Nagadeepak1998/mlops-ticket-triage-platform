"""Generate a local synthetic support ticket CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

from ml.data import generate_synthetic_tickets, save_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic support ticket data")
    parser.add_argument("--output", default="data/generated/support_tickets.csv")
    parser.add_argument("--rows-per-class", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = generate_synthetic_tickets(rows_per_class=args.rows_per_class, seed=args.seed)
    output_path = save_dataset(df, Path(args.output))
    print(f"Wrote {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()

