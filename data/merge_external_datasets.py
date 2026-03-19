"""
External Dataset Merger for Spatial Reasoning.

Downloads StepGame (MIT) and bAbI Task 17 (CC-BY 3.0) from HuggingFace,
converts them to the project's sims_vsi conversation CSV format,
and merges with (optionally) the original VSI dataset.

Usage:
    python data/merge_external_datasets.py
    python data/merge_external_datasets.py --dry-run
    python data/merge_external_datasets.py --output data/external_spatial_data.csv
    python data/merge_external_datasets.py --include-vsi --vsi-samples 10000
"""

import argparse
import ast
import csv
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "data", "external_spatial_data.csv")
VSI_CSV = os.path.join(PROJECT_ROOT, "sims_vsi_spatial_data.csv")

CSV_COLUMNS = [
    "id", "conversations", "type", "data_source",
    "video", "source_file", "question_type", "fmt", "original_split",
]


def make_conversation(question: str, answer: str) -> str:
    """Build a conversations string matching the format processor.py expects."""
    turns = [
        {
            "from": "human",
            "pwdvalue": None,
            "task": "vsi_obj_rel_direction_easy",
            "value": question,
        },
        {
            "from": "gpt",
            "pwdvalue": None,
            "task": None,
            "value": answer,
        },
    ]
    return str(turns)


def make_row(row_id: str, question: str, answer: str,
             source: str, split: str = "train") -> dict:
    """Build a CSV row in the project format."""
    return {
        "id": row_id,
        "conversations": make_conversation(question, answer),
        "type": "",
        "data_source": source,
        "video": "",
        "source_file": "",
        "question_type": "obj_rel_direction_easy",
        "fmt": "oe",
        "original_split": split,
    }


# ---------------------------------------------------------------------------
# StepGame converter
# ---------------------------------------------------------------------------

def load_stepgame(max_samples: int = 60000) -> list[dict]:
    """
    Load StepGame from HuggingFace and convert to project row format.
    Filters to binary left/right labels only.
    MIT License — https://huggingface.co/datasets/ZhengyanShi/StepGame
    """
    try:
        from datasets import load_dataset as hf_load
    except ImportError:
        print("ERROR: 'datasets' library not found. Run: pip install datasets")
        sys.exit(1)

    print("Downloading StepGame (MIT)...")
    ds = hf_load("ZhengyanShi/StepGame", trust_remote_code=True)

    rows = []
    splits_to_use = ["train", "validation", "test"]

    for split_name in splits_to_use:
        if split_name not in ds:
            continue
        for item in ds[split_name]:
            label = (item.get("label") or "").strip().lower()
            if label not in ("left", "right"):
                continue

            # story is a list of sentences — join into single context string
            story_raw = item.get("story") or item.get("context") or []
            story = " ".join(story_raw) if isinstance(story_raw, list) else str(story_raw)
            question_text = item.get("question") or ""
            if not question_text:
                continue

            full_question = f"{story.strip()} {question_text.strip()}".strip()
            row_id = f"stepgame__{len(rows)}"
            rows.append(make_row(row_id, full_question, label,
                                 source="stepgame", split=split_name))
            if len(rows) >= max_samples:
                break
        if len(rows) >= max_samples:
            break

    print(f"  StepGame: {len(rows)} binary (left/right) rows")
    return rows


# ---------------------------------------------------------------------------
# bAbI Task 17 converter
# ---------------------------------------------------------------------------

def load_babi_task17(max_samples: int = 10000) -> list[dict]:
    """
    Load bAbI Task 17 (Positional Reasoning) from HuggingFace.
    Filters to left/right answers only.
    CC-BY 3.0 — https://huggingface.co/datasets/facebook/babi_qa
    """
    try:
        from datasets import load_dataset as hf_load
    except ImportError:
        print("ERROR: 'datasets' library not found. Run: pip install datasets")
        sys.exit(1)

    # Use Muennighoff/babi — parquet format, no deprecated loading script
    print("Downloading bAbI Task 17 (CC-BY 3.0) via Muennighoff/babi...")
    try:
        ds = hf_load("Muennighoff/babi")
    except Exception as e:
        print(f"  WARNING: Could not load bAbI: {e}")
        return []

    rows = []
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        for item in ds[split_name]:
            # Only Task 17 = Positional Reasoning
            if item.get("task") != 17:
                continue
            # Task 17 uses yes/no: "Is X to the right of Y?" → yes
            # Convert: only take "yes" answers, extract direction from question
            raw_answer = (item.get("answer") or "").strip().lower()
            if raw_answer != "yes":
                continue  # skip "no" — direction is ambiguous

            question_text = (item.get("question") or "").strip().lower()
            if "to the left of" in question_text:
                answer = "left"
            elif "to the right of" in question_text:
                answer = "right"
            else:
                continue  # above/below — skip

            passage = (item.get("passage") or "").strip()
            # Reframe as open-ended: "Is X to the left or right of Y?"
            import re
            reframed = re.sub(
                r"is (.+?) to the (left|right) of (.+?)\?",
                r"Is \1 to the left or right of \3?",
                item.get("question", ""),
                flags=re.IGNORECASE,
            )
            full_question = f"{passage} {reframed}".strip()
            row_id = f"babi17__{len(rows)}"
            rows.append(make_row(row_id, full_question, answer,
                                 source="babi_task17", split=split_name))
            if len(rows) >= max_samples:
                break
        if len(rows) >= max_samples:
            break

    print(f"  bAbI Task 17: {len(rows)} binary (left/right) rows")
    return rows


# ---------------------------------------------------------------------------
# Optional: load rows from the original VSI CSV
# ---------------------------------------------------------------------------

def load_vsi_rows(max_samples: int = 10000) -> list[dict]:
    """Read raw rows from the original VSI CSV (read-only, no parsing)."""
    print(f"Reading VSI CSV (max {max_samples} rows)...")
    rows = []
    with open(VSI_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
            if len(rows) >= max_samples:
                break
    print(f"  VSI: {len(rows)} rows")
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Merge StepGame + bAbI into project CSV format"
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--stepgame-samples", type=int, default=60000,
        help="Max StepGame rows to include (default: 60000)"
    )
    parser.add_argument(
        "--babi-samples", type=int, default=10000,
        help="Max bAbI Task 17 rows to include (default: 10000)"
    )
    parser.add_argument(
        "--include-vsi", action="store_true",
        help="Also include rows from the original VSI CSV"
    )
    parser.add_argument(
        "--vsi-samples", type=int, default=10000,
        help="Max VSI rows to include when --include-vsi (default: 10000)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Download and count rows but do not write output file"
    )
    args = parser.parse_args()

    all_rows = []

    # StepGame
    sg_rows = load_stepgame(args.stepgame_samples)
    all_rows.extend(sg_rows)

    # bAbI Task 17
    babi_rows = load_babi_task17(args.babi_samples)
    all_rows.extend(babi_rows)

    # Optional: original VSI data
    if args.include_vsi:
        vsi_rows = load_vsi_rows(args.vsi_samples)
        all_rows.extend(vsi_rows)

    print(f"\nTotal merged rows: {len(all_rows)}")

    if args.dry_run:
        print("Dry run — no file written.")
        # Show a sample row
        if all_rows:
            print("\nSample row (first StepGame):")
            for k, v in list(all_rows[0].items()):
                print(f"  {k}: {str(v)[:120]}")
        return

    # Write output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in all_rows:
            # Ensure all columns exist (fill missing with empty string)
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})

    print(f"Written to: {args.output}")
    print("\nNext step:")
    print(f"  python main.py train --data-file {args.output} "
          f"--max-samples {len(all_rows)} --setup-rag")


if __name__ == "__main__":
    main()
