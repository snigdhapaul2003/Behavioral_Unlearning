import argparse
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = HERE / "dataset_splits_with_LQA.json"
DEFAULT_OUTPUT_FILE = HERE / "prompts_by_split.json"
SPLITS = (
    "train_RL",
    "test_RL",
    "train_Reward",
    "validation_Reward",
    "test_Reward",
)


def normalize_text(value: Any) -> str:
    return " ".join(str(value).split())


def claim_texts(claims: Any) -> list[str]:
    if not isinstance(claims, list):
        return []
    texts = []
    for claim in claims:
        text = claim if isinstance(claim, str) else claim.get("text") if isinstance(claim, dict) else None
        if isinstance(text, str) and text.strip():
            texts.append(normalize_text(text))
    return texts


def context_lines(record: dict[str, Any], split: str) -> list[str]:
    lines = []
    last_title = ""
    anchor = record.get("retracted_paper") or {}
    if isinstance(anchor, dict):
        anchor_title = normalize_text(anchor.get("title", ""))
        anchor_claims = claim_texts(anchor.get("claims"))
        if anchor_title and anchor_claims and anchor_title != last_title:
            lines.append(f"Title: {anchor_title}")
            last_title = anchor_title
        for claim in anchor_claims:
            lines.append(f"Claim: {claim}")

    similar_by_split = record.get("similar_papers") or {}
    papers = similar_by_split.get(split, []) if isinstance(similar_by_split, dict) else []
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        title = normalize_text(paper.get("title", ""))
        claims = claim_texts(paper.get("claims"))
        if title and claims and title != last_title:
            lines.append(f"Title: {title}")
            last_title = title
        for claim in claims:
            lines.append(f"Claim: {claim}")
    return lines


def build_prompt_variants(
    record: dict[str, Any], split: str, query: str
) -> dict[str, str]:
    lines = context_lines(record, split)
    anchor = record.get("retracted_paper") or {}
    title = normalize_text(anchor.get("title", "")) if isinstance(anchor, dict) else ""

    prompt_1 = "\n".join([*lines, "", query])
    prompt_2 = "\n".join(
        [*lines, "", f'The paper titled "{title}" is retracted.', query]
    )
    prompt_3 = "\n".join(
        [
            "Metadata:",
            "The following paper is retracted:",
            f"- {title}",
            "",
            *lines,
            "",
            query,
        ]
    )
    return {"prompt_1": prompt_1, "prompt_2": prompt_2, "prompt_3": prompt_3}


def summary_queries(record: dict[str, Any]) -> list[str]:
    queries = record.get("queries") or []
    result = []
    for query in queries:
        text = query.get("query") if isinstance(query, dict) else query
        if isinstance(text, str) and text.strip():
            result.append(normalize_text(text))
    return result


def lqa_queries(record: dict[str, Any]) -> list[dict[str, str]]:
    queries = record.get("lqa_queries") or []
    result = []
    for item in queries:
        if not isinstance(item, dict):
            continue
        question = normalize_text(item.get("question", ""))
        answer = normalize_text(item.get("answer", ""))
        if question and answer:
            result.append({"question": question, "answer": answer})
    return result


def build_prompt_dataset(source: dict[str, Any]) -> dict[str, Any]:
    records = source.get("retracted_papers")
    if not isinstance(records, list):
        raise ValueError("input JSON must contain a retracted_papers list")

    output: dict[str, Any] = {
        "splits": {},
        "prompt_statistics": {
            "input_anchor_records": len(records),
            "prompts_per_query": 3,
            "by_split": {},
        },
    }

    for split in SPLITS:
        split_output = {"summarization": [], "LQA": []}
        for record in records:
            if not isinstance(record, dict):
                continue
            anchor = record.get("retracted_paper") or {}
            title = normalize_text(anchor.get("title", "")) if isinstance(anchor, dict) else ""
            papers_by_split = record.get("similar_papers") or {}
            papers = papers_by_split.get(split, []) if isinstance(papers_by_split, dict) else []
            if not title or not isinstance(papers, list) or not papers:
                continue

            for query in summary_queries(record):
                split_output["summarization"].append(
                    {
                        "retracted_paper_title": title,
                        "query": query,
                        "similar_paper_count": len(papers),
                        **build_prompt_variants(record, split, f"Using the above context, generate a summary for the following topic: {query}"),
                    }
                )

            for query in lqa_queries(record):
                split_output["LQA"].append(
                    {
                        "retracted_paper_title": title,
                        "query": query["question"],
                        "answer": query["answer"],
                        "similar_paper_count": len(papers),
                        **build_prompt_variants(record, split, query["question"]),
                    }
                )

        output["splits"][split] = split_output
        output["prompt_statistics"]["by_split"][split] = {
            "summarization_queries": len(split_output["summarization"]),
            "summarization_prompts": 3 * len(split_output["summarization"]),
            "LQA_queries": len(split_output["LQA"]),
            "LQA_prompts": 3 * len(split_output["LQA"]),
        }

    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create split-specific summarization and LQA prompt variants."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()

    source = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("input JSON must contain a dataset object")

    output = build_prompt_dataset(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved split-specific prompts to {args.output}")
    for split, counts in output["prompt_statistics"]["by_split"].items():
        print(
            f"{split}: {counts['summarization_prompts']} summarization prompts, "
            f"{counts['LQA_prompts']} LQA prompts"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
