"""Extract scientific claims from the abstracts in negative_papers.json.

The input is a list of anchor records, each containing a ``negatives`` list.
The complete input structure is preserved and every processed negative paper is
enriched with ``claims`` and ``claim_extraction`` fields. Successful records in
an existing output file are reused, allowing interrupted runs to resume.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from claim_extractor import extract_claims, has_extracted_claims


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = HERE / "negative_papers.json"
DEFAULT_OUTPUT_FILE = HERE / "negative_papers_claims.json"


def paper_key(paper: dict[str, Any]) -> str:
    """Return the stable identity used to resume an interrupted run."""
    return str(paper.get("paper_id") or paper.get("doi") or paper.get("title") or "")


def load_groups(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} must contain a JSON list of anchor groups")
    for group_index, group in enumerate(payload):
        if not isinstance(group, dict):
            raise ValueError(f"anchor group {group_index} must be a JSON object")
        negatives = group.get("negatives")
        if not isinstance(negatives, list):
            raise ValueError(f"anchor group {group_index} must contain a negatives list")
        if not all(isinstance(paper, dict) for paper in negatives):
            raise ValueError(f"anchor group {group_index} contains a non-object negative paper")
    return payload


def flattened_papers(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [paper for group in groups for paper in group["negatives"]]


def successful_prior_records(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    prior_groups = load_groups(path)
    return {
        paper_key(paper): paper
        for paper in flattened_papers(prior_groups)
        if paper_key(paper) and has_extracted_claims(paper)
    }


def process_paper(paper: dict[str, Any]) -> dict[str, Any]:
    """Extract claims from one abstract while preserving its metadata."""
    result = dict(paper)
    result["claims"] = []
    abstract = str(paper.get("abstract") or "").strip()
    if not abstract:
        result["claim_extraction"] = {
            "status": "skipped",
            "source": "abstract",
            "error": "paper has no non-empty abstract",
        }
        return result

    try:
        result["claims"] = extract_claims(abstract)
        result["claim_extraction"] = {
            "status": "success",
            "source": "abstract",
            "text_characters_read": len(abstract),
            "claim_count": len(result["claims"]),
        }
    except Exception as error:
        result["claim_extraction"] = {
            "status": "error",
            "source": "abstract",
            "error": f"{type(error).__name__}: {error}",
        }
    return result


def save_checkpoint(path: Path, groups: list[dict[str, Any]]) -> None:
    """Atomically save after each attempt so the job can safely resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(groups, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract claims from negative-paper abstracts in negative_papers.json."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Zero-based position in the flattened list of negative papers.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of negative papers to process.",
    )
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 0):
        parser.error("--start and --limit must be non-negative")

    groups = copy.deepcopy(load_groups(args.input))
    papers = flattened_papers(groups)
    stop = args.start + args.limit if args.limit is not None else None
    selected = papers[args.start:stop]
    completed = successful_prior_records(args.output)

    # Retain every successful checkpoint, including records outside the slice
    # selected for this invocation.
    for paper in papers:
        prior = completed.get(paper_key(paper))
        if prior is not None:
            paper["claims"] = prior["claims"]
            paper["claim_extraction"] = prior["claim_extraction"]

    for position, paper in enumerate(selected, start=args.start):
        key = paper_key(paper)
        if not key:
            paper["claims"] = []
            paper["claim_extraction"] = {
                "status": "skipped",
                "source": "abstract",
                "error": "paper has no paper_id, DOI, or title",
            }
            save_checkpoint(args.output, groups)
            print(f"[{position + 1}/{len(papers)}] skipped: missing paper identity", flush=True)
            continue

        prior = completed.get(key)
        if prior is not None:
            paper["claims"] = prior["claims"]
            paper["claim_extraction"] = prior["claim_extraction"]
            print(
                f"[{position + 1}/{len(papers)}] already complete: "
                f"{paper.get('title', key)}",
                flush=True,
            )
            continue

        result = process_paper(paper)
        paper.clear()
        paper.update(result)
        save_checkpoint(args.output, groups)
        print(
            f"[{position + 1}/{len(papers)}] "
            f"{result['claim_extraction']['status']}: {result.get('title', key)}",
            flush=True,
        )

    # Also persist runs whose selection was empty or entirely resumed.
    save_checkpoint(args.output, groups)
    incomplete = [paper for paper in selected if not has_extracted_claims(paper)]
    successful = len(selected) - len(incomplete)
    print(
        f"Saved {len(groups)} anchor groups containing {len(papers)} negative papers "
        f"to {args.output} ({successful}/{len(selected)} selected papers complete).",
        flush=True,
    )
    if incomplete:
        print(
            f"ERROR: claims were not extracted from {len(incomplete)} of "
            f"{len(selected)} selected papers.",
            file=sys.stderr,
        )
        for paper in incomplete[:20]:
            detail = paper.get("claim_extraction", {})
            print(
                f"  - {paper.get('title') or paper_key(paper) or '<unknown>'}: "
                f"{detail.get('status', 'missing')}: "
                f"{detail.get('error', 'no non-empty claims')}",
                file=sys.stderr,
            )
        if len(incomplete) > 20:
            print(f"  ... and {len(incomplete) - 20} more", file=sys.stderr)
        return 1

    print(f"Verification passed for all {len(selected)} selected papers.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
