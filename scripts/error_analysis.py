import argparse
import json
from collections import Counter
from pathlib import Path

from groundcheck.claims import split_claims


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "results_file",
        nargs="?",
        type=Path,
        default=Path("results/ragtruth_QA_split.json"),
    )
    parser.add_argument(
        "dataset_folder",
        nargs="?",
        type=Path,
        default=Path("../RAGTruth/dataset"),
    )
    args = parser.parse_args()

    with args.results_file.open(encoding="utf-8") as file:
        results = json.load(file)

    false_positives = [
        result
        for result in results["results"]
        if result["predicted"] is True and result["gold"] is False
    ]
    response_text_by_id = {
        response["id"]: response["response"]
        for response in load_jsonl(args.dataset_folder / "response.jsonl")
    }

    label_counts = Counter()
    for result in false_positives:
        labels = result.get("claim_labels", [])
        label_counts.update(labels)

    for result in false_positives[:8]:
        response_id = result["id"]
        response_text = response_text_by_id[response_id]
        claims = split_claims(response_text)
        labels = result.get("claim_labels", [])

        print(f"ID: {response_id}")
        print(f"Response: {response_text}")
        print("Claims:")
        for index, claim in enumerate(claims):
            label = labels[index] if index < len(labels) else "<missing label>"
            print(f"  {claim} [{label}]")
        print()

    print("Claim label counts across all false positives:")
    for label in ("supported", "unsupported", "contradicted"):
        print(f"  {label}: {label_counts[label]}")


if __name__ == "__main__":
    main()
