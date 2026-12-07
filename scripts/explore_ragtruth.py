import argparse
import json
from collections import Counter
from pathlib import Path


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset_folder",
        nargs="?",
        type=Path,
        default=Path("../RAGTruth/dataset"),
    )
    dataset_folder = parser.parse_args().dataset_folder

    source_info_by_id = {
        item["source_id"]: item
        for item in load_jsonl(dataset_folder / "source_info.jsonl")
    }

    task_type_counts = Counter()
    split_counts = Counter()
    labeled_counts = Counter()
    qa_example = None
    labeled_example = None

    for response in load_jsonl(dataset_folder / "response.jsonl"):
        source = source_info_by_id.get(response["source_id"])
        if source is None:
            continue

        task_type = source.get("task_type", "Unknown")
        task_type_counts[task_type] += 1
        split_counts[response.get("split", "Unknown")] += 1

        labels = response.get("labels", [])
        if labels:
            labeled_counts[task_type] += 1
            if labeled_example is None:
                labeled_example = labels

        if qa_example is None and "qa" in str(task_type).lower():
            qa_example = (source, response)

    print("Responses per task_type:")
    for task_type, count in sorted(task_type_counts.items()):
        print(f"  {task_type}: {count}")

    print("\nResponses per split:")
    for split, count in sorted(split_counts.items()):
        print(f"  {split}: {count}")

    print("\nResponses with non-empty labels per task_type:")
    for task_type, total in sorted(task_type_counts.items()):
        percentage = labeled_counts[task_type] / total * 100
        print(f"  {task_type}: {percentage:.2f}%")

    if qa_example is None:
        print('\nNo example with a task_type containing "QA" was found.')
    else:
        source, response = qa_example
        source_text = str(source.get("source_info", ""))
        prompt = str(source.get("prompt", ""))
        print("\nQA example:")
        print(f"  source_info Python type: {type(source.get('source_info')).__name__}")
        print(f"  source_info (first 300 characters): {source_text[:300]}")
        print(f"  prompt (first 300 characters): {prompt[:300]}")

    print("\nOne non-empty labels entry:")
    if labeled_example is None:
        print("  No non-empty labels entry was found.")
    else:
        print(json.dumps(labeled_example, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
