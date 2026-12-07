import argparse
import json
import re
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from groundcheck.checker import check


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("../RAGTruth/dataset"))
    parser.add_argument("--task", default="QA")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split-passages", action="store_true")
    args = parser.parse_args()

    source_info_by_id = {
        item["source_id"]: item
        for item in load_jsonl(args.dataset / "source_info.jsonl")
    }
    rows = []
    for response in load_jsonl(args.dataset / "response.jsonl"):
        source = source_info_by_id.get(response["source_id"])
        if (
            source is not None
            and source.get("task_type") == args.task
            and response.get("split") == args.split
        ):
            rows.append((response, source))

    if args.limit is not None:
        rows = rows[:args.limit]

    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0
    quality_counts = Counter()
    results = []

    for response, source in tqdm(rows, desc="Evaluating"):
        source_info = source["source_info"]
        passages = source_info["passages"]
        if args.split_passages:
            sources = [
                passage.strip()
                for passage in re.split(r"passage \d+:", passages)
                if passage.strip()
            ]
        else:
            sources = [passages]

        checked = check(response["response"], sources)
        claim_labels = [claim["label"] for claim in checked["claims"]]
        predicted = any(label != "supported" for label in claim_labels)
        gold = bool(response.get("labels", []))

        if gold and predicted:
            true_positive += 1
        elif predicted:
            false_positive += 1
        elif gold:
            false_negative += 1
        else:
            true_negative += 1

        quality_counts[response.get("quality", "Unknown")] += 1
        results.append(
            {
                "id": response["id"],
                "model": response["model"],
                "gold": gold,
                "predicted": predicted,
                "claim_labels": claim_labels,
            }
        )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = len(rows)
    accuracy = (true_positive + true_negative) / total if total else 0.0
    metrics = {
        "TP": true_positive,
        "FP": false_positive,
        "FN": false_negative,
        "TN": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }

    print("Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
    print("Quality counts:")
    for quality, count in sorted(quality_counts.items()):
        print(f"  {quality}: {count}")

    mode = "split" if args.split_passages else "joined"
    output_path = Path("results") / f"ragtruth_{args.task}_{mode}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({"metrics": metrics, "results": results}, file, ensure_ascii=False, indent=2)
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
