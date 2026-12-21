"""
Convert SemEval-2016 Task 6 (stance detection in tweets) into the ASAG benchmark layout
used by ASAG_Data_Loader (same columns and files as asag_benchmarks/beetle).

Source: stance-data-all-annotations.zip from
https://www.saifmohammad.com/WebDocs/stance-data-all-annotations.zip

Usage:
    python scripts_asag/data_processing/prepare_stance.py --raw_dir <folder with data-all-annotations/*.txt>

Output (asag_benchmarks/stance/):
    train.csv     Subtask A training + trial data (5 targets, 2914 tweets)
    test_ua.csv   Subtask A test data (same 5 targets, 1249 tweets)
    test_uq.csv   Subtask B test data (unseen target "Donald Trump", 707 tweets)
    question_meta.json
"""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd

LABEL2LEVEL = {"AGAINST": 0, "NONE": 1, "FAVOR": 2}

RUBRIC_TEMPLATE = {
    "0": "Against: The author of the tweet opposes {target}; the tweet argues against it or supports an opposing position.",
    "1": "None: The tweet expresses neither support for nor opposition to {target}, or no stance toward it can be inferred.",
    "2": "Favor: The author of the tweet supports {target}; the tweet argues for it or defends it.",
}

SPLITS = {
    "train": ["trainingdata-all-annotations.txt", "trialdata-all-annotations.txt"],
    "test_ua": ["testdata-taskA-all-annotations.txt"],
    "test_uq": ["testdata-taskB-all-annotations.txt"],
}


def target_id(target: str) -> str:
    return target.lower().replace(" ", "_")


def question_text(target: str) -> str:
    return f"What is the stance of the tweet author toward {target}?"


def read_annotations(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    rows = list(csv.reader(text.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
    header, body = rows[0], rows[1:]
    return pd.DataFrame(body, columns=header)


def convert_split(raw_dir: Path, files: list[str]) -> pd.DataFrame:
    df = pd.concat([read_annotations(raw_dir / f) for f in files], ignore_index=True)
    tweets = df["Tweet"].str.replace("#SemST", "", regex=False).str.split().str.join(" ")
    return pd.DataFrame({
        "id": "stance." + df["ID"].astype(str),
        "question_id": df["Target"].map(target_id),
        "question": df["Target"].map(question_text),
        "sample_solution": df["Target"],
        "answer": tweets,
        "level": df["Stance"].map(LABEL2LEVEL).astype(int),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True, type=Path)
    parser.add_argument("--out_dir", default=Path("asag_benchmarks/stance"), type=Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = {}
    for split, files in SPLITS.items():
        df = convert_split(args.raw_dir, files)
        df.to_csv(args.out_dir / f"{split}.csv", index=False)
        for qid, target in zip(df["question_id"], df["sample_solution"]):
            targets[qid] = target
        print(f"{split}: {len(df)} rows, levels {df['level'].value_counts().sort_index().to_dict()}, "
              f"targets {sorted(df['question_id'].unique())}")

    meta = {
        qid: {
            "question": question_text(target),
            "sample_solution": [target],
            "rubrics": {k: v.format(target=target) for k, v in RUBRIC_TEMPLATE.items()},
        }
        for qid, target in sorted(targets.items())
    }
    with open(args.out_dir / "question_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"question_meta.json: {len(meta)} targets")


if __name__ == "__main__":
    main()
