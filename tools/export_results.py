#!/usr/bin/env python3
"""
Export standardized Markdown comparison tables, CSVs, and publication plots from measured runs.
Never fabricates experimental numbers.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evigeo.eval.report_exporter import (
    export_publication_plots,
    format_markdown_comparison_table,
    load_experiment_summaries,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate measured experiment outputs into tables & figures")
    parser.add_argument("--exp-dirs", nargs="+", required=True, help="Experiment directories containing summary.json")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write comparison tables & plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    records = load_experiment_summaries(args.exp_dirs)
    if not records:
        print("No valid summary.json records found in --exp-dirs; nothing exported.")
        sys.exit(1)

    md_table = format_markdown_comparison_table(records)
    md_path = os.path.join(args.output_dir, "comparison_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Measured Experimental Comparison\n\n" + md_table + "\n")

    plots = export_publication_plots(args.exp_dirs, args.output_dir)
    print(md_table)
    print(f"\nExported Markdown table: {md_path}")
    for p in plots:
        print(f"Exported artifact: {p}")


if __name__ == "__main__":
    main()
