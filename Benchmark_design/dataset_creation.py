import argparse
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = HERE / "downloaded_papers_similar_papers_claims.json"
DEFAULT_OUTPUT_FILE = HERE / "dataset_splits.json"
SPLIT_RATIOS = {
    "train_RL": 0.25,
    "test_RL": 0.25,
    "train_Reward": 0.30,
    "validation_Reward": 0.10,
    "test_Reward": 0.10,
}


def claim_texts(claims: Any) -> list[str]:
    if not isinstance(claims, list):
        return []
    return [
        claim["text"].strip()
        for claim in claims
        if isinstance(claim, dict)
        and isinstance(claim.get("text"), str)
        and claim["text"].strip()
    ]


def allocate_split_sizes(item_count: int) -> dict[str, int]:
    """Allocate items by largest remainder, breaking ties in split order."""
    exact_sizes = [item_count * ratio for ratio in SPLIT_RATIOS.values()]
    sizes = [int(size) for size in exact_sizes]
    remaining = item_count - sum(sizes)
    remainder_order = sorted(
        range(len(exact_sizes)),
        key=lambda index: (-(exact_sizes[index] - sizes[index]), index),
    )
    for index in remainder_order[:remaining]:
        sizes[index] += 1
    return dict(zip(SPLIT_RATIOS, sizes))


def create_dataset(records: list[Any]) -> dict[str, Any]:
    dataset: dict[str, Any] = {
        "split_ratios": SPLIT_RATIOS,
        "summary": {
            "retracted_papers": 0,
            "successful_similar_papers": 0,
            "samples_per_split": {split: 0 for split in SPLIT_RATIOS},
        },
        "retracted_papers": [],
    }

    for record in records:
        if not isinstance(record, dict):
            continue
        anchor = record.get("anchor_paper")
        if not isinstance(anchor, dict):
            continue

        anchor_title = anchor.get("title")
        if not isinstance(anchor_title, str) or not anchor_title.strip():
            continue

        successful_papers = []
        for paper in record.get("similar_papers") or []:
            if not isinstance(paper, dict):
                continue
            extraction = paper.get("claim_extraction")
            if not isinstance(extraction, dict) or extraction.get("status") != "success":
                continue
            claims = claim_texts(paper.get("claims"))
            if not claims:
                continue
            title = paper.get("title")
            if not isinstance(title, str) or not title.strip():
                continue
            successful_papers.append({"title": title, "claims": claims})

        queries = [
            query["query"]
            for query in record.get("search_queries") or []
            if isinstance(query, dict)
            and isinstance(query.get("query"), str)
            and query["query"].strip()
        ]
        anchor_claims = claim_texts(anchor.get("claims"))
        split_sizes = allocate_split_sizes(len(successful_papers))
        dataset["summary"]["retracted_papers"] += 1
        dataset["summary"]["successful_similar_papers"] += len(successful_papers)

        similar_papers_by_split = {split: [] for split in SPLIT_RATIOS}
        offset = 0
        for split, size in split_sizes.items():
            selected_papers = successful_papers[offset : offset + size]
            offset += size
            for paper in selected_papers:
                similar_papers_by_split[split].append(paper)
                dataset["summary"]["samples_per_split"][split] += 1

        dataset["retracted_papers"].append(
            {
                "retracted_paper": {
                    "title": anchor_title,
                    "claims": anchor_claims,
                },
                "queries": queries,
                "similar_papers": similar_papers_by_split,
            }
        )

    return dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create train/test splits from successfully extracted similar-paper claims."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()

    records = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("input JSON must contain a list of retracted-paper records")

    dataset = create_dataset(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved dataset to {args.output}")
    print(f"Retracted papers: {dataset['summary']['retracted_papers']}")
    for split, count in dataset["summary"]["samples_per_split"].items():
        print(f"{split}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())