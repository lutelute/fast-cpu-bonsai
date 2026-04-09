#!/usr/bin/env python3
"""Compare benchmark results across machines.

Usage:
    python3 compare.py bench/results/*.json
"""

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        results_dir = Path(__file__).parent / "results"
        files = sorted(results_dir.glob("*.json"))
    else:
        files = [Path(f) for f in sys.argv[1:]]

    if not files:
        print("No result files found.")
        return

    rows = []
    for f in files:
        with open(f) as fp:
            d = json.load(fp)
        r = d.get("results", {})
        rows.append({
            "host": d.get("hostname", "?"),
            "cpu": d.get("cpu", "?")[:30],
            "threads": d.get("threads", "?"),
            "prompt": r.get("short_prompt_tps") or r.get("long_prompt_tps") or "-",
            "gen": r.get("short_gen_tps") or r.get("long_gen_tps") or "-",
            "date": d.get("date", "")[:10],
        })

    # Print table
    print(f"\n{'Host':<20s} {'CPU':<32s} {'Thr':>4s} {'Prompt':>8s} {'Gen':>8s} {'Date':<12s}")
    print("-" * 90)
    for r in rows:
        print(f"{r['host']:<20s} {r['cpu']:<32s} {str(r['threads']):>4s} "
              f"{str(r['prompt']):>8s} {str(r['gen']):>8s} {r['date']:<12s}")
    print()


if __name__ == "__main__":
    main()
