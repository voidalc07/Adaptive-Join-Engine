"""Generate deterministic CSV inputs for QueryPilot demos and tests."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Sequence


CUSTOMER_COUNT = 1_000
ORDER_COUNT = 50_000
EVENT_A_COUNT = 5_000
EVENT_B_COUNT = 7_500
RANDOM_SEED = 20260727


def _write_customers(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("customer_id", "name", "email"))
        for customer_id in range(1, CUSTOMER_COUNT + 1):
            writer.writerow(
                (
                    customer_id,
                    f"Customer {customer_id:04d}",
                    f"customer{customer_id:04d}@example.com",
                )
            )


def _write_orders(path: Path, rng: random.Random) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("order_id", "customer_id", "amount", "status"))
        statuses = ("pending", "paid", "shipped", "complete")

        for order_id in range(1, ORDER_COUNT + 1):
            # Eighty percent of orders belong to the first 10% of customers.
            # This gives join implementations a visible hot-key distribution
            # while retaining matches throughout the full customer table.
            if rng.random() < 0.8:
                customer_id = rng.randint(1, 100)
            else:
                customer_id = rng.randint(101, CUSTOMER_COUNT)

            amount_cents = rng.randint(500, 50_000)
            writer.writerow(
                (
                    order_id,
                    customer_id,
                    f"{amount_cents / 100:.2f}",
                    statuses[order_id % len(statuses)],
                )
            )


def _write_events_a(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("event_id", "event_type", "source"))
        for event_id in range(1, EVENT_A_COUNT + 1):
            writer.writerow(
                (
                    f"{event_id:05d}",
                    f"type_{event_id % 8}",
                    f"source_{event_id % 12}",
                )
            )


def _write_events_b(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("event_id", "value", "region"))
        # Starting below events_a's upper bound and using ascending IDs gives
        # the pair a substantial, predictable join while keeping both sorted.
        for event_id in range(2_501, 2_501 + EVENT_B_COUNT):
            writer.writerow(
                (f"{event_id:05d}", event_id * 3, f"region_{event_id % 5}")
            )


def generate_demo_data(output_dir: str | Path) -> dict[str, Path]:
    """Write all demo CSVs to *output_dir* and return their paths by stem."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths = {
        "customers": destination / "customers.csv",
        "orders": destination / "orders.csv",
        "events_a": destination / "events_a.csv",
        "events_b": destination / "events_b.csv",
    }

    rng = random.Random(RANDOM_SEED)
    _write_customers(paths["customers"])
    _write_orders(paths["orders"], rng)
    _write_events_a(paths["events_a"])
    _write_events_b(paths["events_b"])
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="destination directory (default: this demo_data directory)",
    )
    args = parser.parse_args(argv)

    paths = generate_demo_data(args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
