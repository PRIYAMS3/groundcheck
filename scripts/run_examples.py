import json
from groundcheck.checker import check

with open("data/examples.json", encoding="utf-8") as f:
    examples = json.load(f)

correct = 0
for ex in examples:
    result = check(ex["answer"], ex["sources"])
    predicted = result["claims"][0]["label"]
    ok = predicted == ex["expected"]
    correct += ok
    print(f"{'OK ' if ok else 'BAD'} expected={ex['expected']:<13} predicted={predicted:<13} | {ex['answer']}")

print(f"\n{correct}/{len(examples)} correct")