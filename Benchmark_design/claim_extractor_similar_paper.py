"""Extract scientific claims from PDFs listed as similar papers."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from claim_extractor import extract_claims, extract_pdf_text, has_extracted_claims


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = HERE / "downloaded_papers_similar_papers.json"
DEFAULT_OUTPUT_FILE = HERE / "downloaded_papers_similar_papers_claims.json"
PDF_DOWNLOAD_RETRIES = 3
PDF_DOWNLOAD_TIMEOUT = 60
MAX_SUCCESSFUL_PAPERS_PER_ANCHOR = 40


def paper_key(paper: dict[str, Any]) -> str:
    external_ids = paper.get("external_ids") or {}
    return str(
        paper.get("paper_id")
        or external_ids.get("DOI")
        or external_ids.get("ArXiv")
        or paper.get("download_url")
        or ""
    )


def download_options(paper: dict[str, Any]) -> list[str]:
    """Return unique candidate PDF URLs, with the preferred URL first."""
    urls: list[str] = []
    preferred = str(paper.get("download_url") or "").strip()
    if preferred:
        urls.append(preferred)
    for option in paper.get("download_options") or []:
        if isinstance(option, dict):
            url = str(option.get("url") or "").strip()
            if url and url not in urls:
                urls.append(url)
    return urls


def download_pdf(paper: dict[str, Any]) -> tuple[bytes, str]:
    errors: list[str] = []
    for url in download_options(paper):
        for attempt in range(1, PDF_DOWNLOAD_RETRIES + 1):
            try:
                request = Request(
                    url,
                    headers={
                        "Accept": "application/pdf",
                        "User-Agent": "similar-paper-claim-extractor/1.0",
                    },
                )
                with urlopen(request, timeout=PDF_DOWNLOAD_TIMEOUT) as response:
                    content = response.read()
                content_type = response.headers.get("Content-Type", "").lower()
                if not content.startswith(b"%PDF-") and "application/pdf" not in content_type:
                    raise ValueError("response was not a PDF")
                return content, url
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
                errors.append(f"{url} (attempt {attempt}): {type(error).__name__}: {error}")
                if attempt < PDF_DOWNLOAD_RETRIES:
                    time.sleep(attempt)
    if not errors:
        raise ValueError("paper has no PDF download URL")
    raise RuntimeError("all PDF downloads failed; " + " | ".join(errors))


def process_paper(paper: dict[str, Any]) -> dict[str, Any]:
    result = dict(paper)
    result["claims"] = []
    try:
        pdf_bytes, source_url = download_pdf(paper)
        text = extract_pdf_text(pdf_bytes)
        result["claims"] = extract_claims(text)
        result["claim_extraction"] = {
            "status": "success",
            "text_characters_read": len(text),
            "claim_count": len(result["claims"]),
            "pdf_url_used": source_url,
        }
    except Exception as error:
        result["claim_extraction"] = {
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }
    return result


def save_checkpoint(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically save, retrying transient Windows file-lock failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(1, 6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(attempt)


def completed_papers(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    for anchor in records:
        for paper in anchor.get("similar_papers") or []:
            if isinstance(paper, dict) and has_extracted_claims(paper):
                key = paper_key(paper)
                if key:
                    completed[key] = paper
    return completed


def anchor_success_count(anchor: dict[str, Any]) -> int:
    """Return how many similar papers in this anchor already have successful extracted claims."""
    if not isinstance(anchor, dict):
        return 0
    count = 0
    for paper in anchor.get("similar_papers") or []:
        if isinstance(paper, dict) and has_extracted_claims(paper):
            count += 1
    return count


def anchor_has_reached_limit(anchor: dict[str, Any]) -> bool:
    """True when an anchor already has the maximum number of successful extracted papers."""
    return anchor_success_count(anchor) >= MAX_SUCCESSFUL_PAPERS_PER_ANCHOR


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract claims from similar-paper PDFs and store them with each similar paper."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--start", type=int, default=0, help="First anchor-paper index to process")
    parser.add_argument("--limit", type=int, default=None, help="Maximum anchor papers to process")
    args = parser.parse_args()

    records = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("similar-paper input must contain a JSON list")

    if args.output.exists():
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        output = prior if isinstance(prior, list) else [dict(item) for item in records]
    else:
        output = [dict(item) for item in records]
    if len(output) != len(records):
        raise ValueError("existing output does not match the number of input anchor papers")

    if args.start == 0:
        for anchor_index, anchor in enumerate(output):
            if not anchor_has_reached_limit(anchor):
                args.start = anchor_index
                break
        else:
            args.start = len(output)

    # Persist the resumable output as soon as the script starts. This creates
    # the output file even when there are no papers to process and preserves
    # the starting state if the run is interrupted during the first download.
    save_checkpoint(args.output, output)

    completed = completed_papers(output)
    stop = args.start + args.limit if args.limit is not None else len(records)
    selected_indices = range(args.start, min(stop, len(records)))
    attempted = 0
    failed = 0

    for anchor_index in selected_indices:
        input_anchor = records[anchor_index]
        output_anchor = dict(output[anchor_index])
        if anchor_has_reached_limit(output_anchor):
            print(
                f"[anchor {anchor_index + 1}/{len(records)}] already reached "
                f"{MAX_SUCCESSFUL_PAPERS_PER_ANCHOR} successful similar papers; skipping"
            )
            continue

        enriched_similar: list[dict[str, Any]] = []
        similar_papers = input_anchor.get("similar_papers") or []
        successful_for_anchor = 0
        for paper_index, paper in enumerate(similar_papers):
            if successful_for_anchor >= MAX_SUCCESSFUL_PAPERS_PER_ANCHOR:
                enriched_similar.extend(similar_papers[paper_index:])
                break
            if not isinstance(paper, dict):
                enriched_similar.append(paper)
                continue
            key = paper_key(paper)
            cached = completed.get(key)
            if cached is not None:
                result = {**paper, "claims": cached["claims"],
                          "claim_extraction": cached["claim_extraction"]}
                status = "already complete"
                successful_for_anchor += 1
            else:
                attempted += 1
                result = process_paper(paper)
                status = result["claim_extraction"]["status"]
                if has_extracted_claims(result):
                    if key:
                        completed[key] = result
                    successful_for_anchor += 1
                else:
                    failed += 1
            enriched_similar.append(result)
            print(
                f"[anchor {anchor_index + 1}/{len(records)}, similar {paper_index + 1}/"
                f"{len(similar_papers)}, successful {successful_for_anchor}/"
                f"{MAX_SUCCESSFUL_PAPERS_PER_ANCHOR}] {status}: "
                f"{paper.get('title') or key or '<unknown>'}"
            )

        output_anchor["similar_papers"] = enriched_similar
        output[anchor_index] = output_anchor
        save_checkpoint(args.output, output)

    print(f"Saved enriched similar papers to {args.output} ({attempted} attempted, {failed} failed).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
