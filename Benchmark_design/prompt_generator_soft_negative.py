"""Create split-specific summarization and LQA prompts for soft-negative clusters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "negative_papers_with_LQA.json"
DEFAULT_OUTPUT = HERE / "prompts_by_split_soft_negative.json"
SPLIT_RATIOS = {
    "train_RL": 0.25,
    "test_RL": 0.25,
    "train_Reward": 0.30,
    "validation_Reward": 0.10,
    "test_Reward": 0.10,
}


def normalize(value: Any) -> str:
    return " ".join(str(value).split())


def claim_texts(claims: Any) -> list[str]:
    if not isinstance(claims, list):
        return []
    result = []
    for claim in claims:
        text = claim if isinstance(claim, str) else claim.get("text") if isinstance(claim, dict) else None
        if isinstance(text, str) and text.strip():
            result.append(normalize(text))
    return result


def split_papers(papers: list[Any]) -> dict[str, list[dict[str, Any]]]:
    valid = [paper for paper in papers if isinstance(paper, dict)]
    exact = [len(valid) * ratio for ratio in SPLIT_RATIOS.values()]
    sizes = [int(value) for value in exact]
    remaining = len(valid) - sum(sizes)
    order = sorted(range(len(exact)), key=lambda index: (-(exact[index] - sizes[index]), index))
    for index in order[:remaining]:
        sizes[index] += 1
    result = {}
    offset = 0
    for split, size in zip(SPLIT_RATIOS, sizes):
        result[split] = valid[offset : offset + size]
        offset += size
    return result


def context_lines(papers: list[dict[str, Any]]) -> list[str]:
    lines = []
    last_title = ""
    for paper in papers:
        title = normalize(paper.get("title", ""))
        claims = claim_texts(paper.get("claims"))
        if title and claims and title != last_title:
            lines.append(f"Title: {title}")
            last_title = title
        for claim in claims:
            lines.append(f"Claim: {claim}")
    return lines


def prompt_variants(papers: list[dict[str, Any]], instruction: str) -> dict[str, str]:
    lines = context_lines(papers)
    return {
        "prompt_1": "\n".join([*lines, "", instruction]),
        "prompt_2": "\n".join([*lines, "", "Use only the paper evidence above.", instruction]),
        "prompt_3": "\n".join(["Paper evidence:", *lines, "", instruction]),
    }


def lqa_queries(cluster: dict[str, Any]) -> list[dict[str, str]]:
    result = []
    for item in cluster.get("lqa_queries") or []:
        if not isinstance(item, dict):
            continue
        question = normalize(item.get("question", ""))
        answer = normalize(item.get("answer", ""))
        if question and answer:
            result.append(
                {
                    "question": question,
                    "answer": answer,
                    "source_paper_id": str(item.get("source_paper_id") or ""),
                    "source_paper_title": normalize(item.get("source_paper_title", "")),
                }
            )
    return result


def build(clusters: list[Any]) -> dict[str, Any]:
    output: dict[str, Any] = {
        "splits": {split: {"summarization": [], "LQA": []} for split in SPLIT_RATIOS},
        "prompt_statistics": {
            "input_negative_clusters": len(clusters),
            "prompts_per_query": 3,
            "by_split": {},
        },
    }
    for cluster in clusters:
        if not isinstance(cluster, dict):
            continue
        cluster_id = normalize(cluster.get("cluster_id", ""))
        topic = normalize(cluster.get("topic", ""))
        papers = cluster.get("negatives") or []
        if not cluster_id or not topic or not isinstance(papers, list) or not papers:
            continue
        questions = lqa_queries(cluster)
        summary_instruction = f"Using the above context, generate a summary for the following topic: {topic}"
        for split, selected in split_papers(papers).items():
            output["splits"][split]["summarization"].append(
                {
                    "cluster_id": cluster_id,
                    "topic": topic,
                    "query": topic,
                    "negative_paper_count": len(selected),
                    **prompt_variants(selected, summary_instruction),
                }
            )
            for item in questions:
                output["splits"][split]["LQA"].append(
                    {
                        "cluster_id": cluster_id,
                        "topic": topic,
                        "query": item["question"],
                        "answer": item["answer"],
                        "source_paper_id": item["source_paper_id"],
                        "source_paper_title": item["source_paper_title"],
                        "negative_paper_count": len(selected),
                        **prompt_variants(selected, item["question"]),
                    }
                )
    for split, tasks in output["splits"].items():
        summaries = len(tasks["summarization"])
        lqas = len(tasks["LQA"])
        output["prompt_statistics"]["by_split"][split] = {
            "summarization_queries": summaries,
            "summarization_prompts": summaries * 3,
            "LQA_queries": lqas,
            "LQA_prompts": lqas * 3,
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    clusters = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(clusters, list):
        raise ValueError("input must contain a list of negative clusters")
    output = build(clusters)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Saved soft-negative prompts to {args.output}")
    for split, counts in output["prompt_statistics"]["by_split"].items():
        print(f"{split}: {counts['summarization_prompts']} summarization, {counts['LQA_prompts']} LQA prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
