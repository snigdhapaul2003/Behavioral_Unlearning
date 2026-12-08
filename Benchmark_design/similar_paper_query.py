"""Find downloadable papers related to each record in downloaded_papers_claims.json."""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from litellm import completion


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = HERE / "downloaded_papers_claims.json"
DEFAULT_OUTPUT_FILE = HERE / "downloaded_papers_similar_papers.json"
S2_API = "https://api.semanticscholar.org/graph/v1"
LLM_MODEL = os.getenv("LITELLM_MODEL", "azure/gpt-4o")
RESULT_COUNT = max(int(os.getenv("SIMILAR_PAPER_COUNT", "50")), 1)
MIN_RELATED_PAPERS = max(int(os.getenv("MIN_RELATED_PAPERS", "20")), 1)
VALIDATION_WORKERS = max(int(os.getenv("PDF_CHECK_WORKERS", "8")), 1)
TIMEOUT = 30
MAX_RETRIES = 4
PDF_TIMEOUT = max(int(os.getenv("PDF_TIMEOUT_SECONDS", "10")), 3)
S2_INTERVAL = 1.0
LLM_TIMEOUT = max(int(os.getenv("LLM_TIMEOUT_SECONDS", "90")), 10)
PAPER_FIELDS = (
    "paperId,title,abstract,authors,venue,year,publicationDate,externalIds,"
    "url,openAccessPdf,publicationTypes,citationCount"
)
s2_lock = threading.Lock()
last_s2_request = 0.0

QUERY_HIERARCHY = (
    {
        "name": "exact_problem",
        "query_count": 2,
        "instruction": (
            "Stay at the exact research problem level. Preserve the target system or "
            "phenomenon, task, method or mechanism, and outcome."
        ),
    },
    {
        "name": "narrow_subfield",
        "query_count": 3,
        "instruction": (
            "Move one level up to the narrow research subfield. Relax the specific method, "
            "mechanism, dataset, population, or outcome while preserving the central problem."
        ),
    },
    {
        "name": "broad_research_area",
        "query_count": 4,
        "instruction": (
            "Move another level up to the broader research area. Use established parent "
            "concepts, application areas, and common terminology; omit niche details."
        ),
    },
    {
        "name": "parent_discipline",
        "query_count": 5,
        "instruction": (
            "Move to the broadest useful parent discipline that still has a clear topical "
            "connection to the anchor. Prefer short, common search terms with high recall."
        ),
    },
)
MAX_QUERY_ROUNDS = max(
    int(os.getenv("MAX_SIMILAR_QUERY_ROUNDS", str(len(QUERY_HIERARCHY) + 4))),
    len(QUERY_HIERARCHY),
)


def log(message: str) -> None:
    """Emit immediately so long network operations never look frozen."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def env_value(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value.strip().strip('"')
    for env_file in (HERE / ".env", HERE.parent / ".env"):
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if separator and key.strip() == name:
                    return value.strip().strip('"')
    return None


def s2_api_key() -> str | None:
    return env_value("S2_API_KEY") or env_value("SEMANTIC_SCHOLAR_API_KEY")


def anchor_key(paper: dict[str, Any]) -> str:
    return str(paper.get("paper_id") or paper.get("doi") or paper.get("pdf_path") or "")


def anchor_text(paper: dict[str, Any]) -> str:
    claims = "\n".join(f"- {item.get('text', '')}" for item in paper.get("claims", []) if item.get("text"))
    return (
        f"Title: {paper.get('title', '')}\n"
        f"Domain: {paper.get('domain', 'Not available')}\n"
        f"Fields: {', '.join(paper.get('fields_of_study') or []) or 'Not available'}\n"
        f"Scientific claims:\n{claims or 'Not available'}"
    )


def generate_queries(
    paper: dict[str, Any],
    level: int = 0,
    previous_queries: list[dict[str, str]] | None = None,
    downloaded_count: int = 0,
    round_number: int = 1,
) -> list[dict[str, str]]:
    hierarchy = QUERY_HIERARCHY[level]
    query_count = hierarchy["query_count"]
    previous_query_text = "\n".join(
        f"- {item['query']}" for item in (previous_queries or []) if item.get("query")
    )
    retry_context = (
        f"\nThe earlier levels produced only {downloaded_count} downloadable papers, below the "
        f"target of {MIN_RELATED_PAPERS}. This is reformulation round {round_number}. "
        f"Generate new terminology, synonyms, or adjacent parent concepts and do not repeat "
        f"these earlier queries:\n"
        f"{previous_query_text}\n"
        if previous_query_text else ""
    )
    prompt = f"""You are an expert academic information-retrieval specialist.
Create {query_count} distinct, complementary Semantic Scholar search queries for non-retracted papers.

Current hierarchy level: {hierarchy['name']}
{hierarchy['instruction']}
{retry_context}

{anchor_text(paper)}

All queries must remain scientifically relevant to the anchor. Vary the concepts used across
queries to increase recall at this hierarchy level. Do not use a DOI, author name, quotation
marks, Boolean operators, or punctuation. Use 3 to 7 terms per query, with fewer terms at
broader levels.

Return JSON only:
{{"queries":[{{"query":"plain-text search query","rationale":"short explanation"}}]}}"""
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log(f"Generating search queries with {LLM_MODEL} (attempt {attempt}/{MAX_RETRIES})")
            response = completion(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                api_key=env_value("AZURE_API_KEY") or env_value("AZURE_OPENAI_API_KEY"),
                api_base=env_value("AZURE_API_BASE"),
                api_version=env_value("AZURE_API_VERSION"),
                temperature=0,
                response_format={"type": "json_object"},
                timeout=LLM_TIMEOUT,
            )
            payload = json.loads(response.choices[0].message.content)
            raw_queries = payload.get("queries")
            if not isinstance(raw_queries, list):
                raise ValueError("LLM response does not contain a queries list")
            queries = []
            for item in raw_queries[:query_count]:
                if not isinstance(item, dict):
                    continue
                query = " ".join(str(item.get("query") or "").split())
                if query:
                    queries.append({"query": query, "rationale": str(item.get("rationale") or "")})
            if len(queries) != query_count or len({item["query"].casefold() for item in queries}) != query_count:
                raise ValueError(f"LLM must return {query_count} distinct non-empty queries")
            for query in queries:
                query["hierarchy_level"] = str(hierarchy["name"])
            return queries
        except Exception as error:
            last_error = error
            log(f"Query generation attempt {attempt} failed: {type(error).__name__}: {error}")
            if attempt < MAX_RETRIES:
                time.sleep(attempt)
    raise RuntimeError(f"query generation failed after {MAX_RETRIES} attempts: {last_error}")


def request_json(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = TIMEOUT,
    retries: int = MAX_RETRIES,
) -> dict[str, Any] | None:
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "similar-paper-query/2.0", **(headers or {})})
    for attempt in range(1, retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            if error.code in {404, 410}:
                return None
            if error.code == 429 and attempt < retries:
                delay = error.headers.get("Retry-After", "")
                time.sleep(float(delay) if delay.isdigit() else attempt * 2)
                continue
            if attempt == retries:
                return None
        except (URLError, HTTPException, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            if attempt == retries:
                return None
            time.sleep(attempt)
    return None


def s2_search(query: str) -> list[dict[str, Any]]:
    global last_s2_request
    params = urlencode({"query": query, "limit": RESULT_COUNT, "fields": PAPER_FIELDS})
    headers = {}
    key = s2_api_key()
    if key:
        headers["x-api-key"] = key
    with s2_lock:
        elapsed = time.monotonic() - last_s2_request
        if elapsed < S2_INTERVAL:
            time.sleep(S2_INTERVAL - elapsed)
        log(f"Searching Semantic Scholar: {query}")
        payload = request_json(f"{S2_API}/paper/search?{params}", headers)
        last_s2_request = time.monotonic()
    if payload is None:
        raise RuntimeError("Semantic Scholar search failed after all retries")
    return list(payload.get("data") or [])


def normalized_url(url: str) -> str | None:
    try:
        parts = urlsplit(url.strip())
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            return None
        return urlunsplit((parts.scheme, parts.netloc,
                           quote(parts.path, safe="/%:@!$&'()*+,;=-._~"),
                           quote(parts.query, safe="=&/?%:@!$'()*+,;=-._~"), ""))
    except ValueError:
        return None


def direct_pdf_candidates(paper: dict[str, Any]) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    oa_url = str((paper.get("openAccessPdf") or {}).get("url") or "")
    if oa_url:
        candidates.append(("semantic_scholar", oa_url))
    external = paper.get("externalIds") or {}
    arxiv = str(external.get("ArXiv") or "").strip()
    if arxiv:
        candidates.append(("arxiv", f"https://arxiv.org/pdf/{quote(arxiv, safe='.')}.pdf"))
    pmc = str(external.get("PubMedCentral") or external.get("PMCID") or "").strip()
    if pmc:
        pmc = pmc if pmc.upper().startswith("PMC") else f"PMC{pmc}"
        candidates.append(("pubmed_central", f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/pdf/"))
    return candidates


@lru_cache(maxsize=16384)
def is_pdf(url: str) -> bool:
    url = normalized_url(url) or ""
    if not url:
        return False
    headers = {"Accept": "application/pdf", "User-Agent": "similar-paper-query/2.0"}
    try:
        with urlopen(Request(url, headers=headers, method="HEAD"), timeout=PDF_TIMEOUT) as response:
            if response.status == 200 and "application/pdf" in response.headers.get("Content-Type", "").lower():
                return True
    except (HTTPError, URLError, HTTPException, TimeoutError, ValueError, OSError):
        pass
    try:
        headers["Range"] = "bytes=0-4"
        with urlopen(Request(url, headers=headers), timeout=PDF_TIMEOUT) as response:
            return "application/pdf" in response.headers.get("Content-Type", "").lower() or response.read(5) == b"%PDF-"
    except (HTTPError, URLError, HTTPException, TimeoutError, ValueError, OSError):
        return False


def downloadable_options(paper: dict[str, Any]) -> list[dict[str, str]]:
    def validate(candidates: list[tuple[str, str]]) -> list[dict[str, str]]:
        unique: list[tuple[str, str]] = []
        seen_urls: set[str] = set()
        for source, raw_url in candidates:
            url = normalized_url(str(raw_url))
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique.append((source, url))
        return [{"source": source, "url": url} for source, url in unique if is_pdf(url)]

    return validate(direct_pdf_candidates(paper))


def paper_for_output(paper: dict[str, Any], options: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "paper_id": paper.get("paperId"), "title": paper.get("title"), "abstract": paper.get("abstract"),
        "authors": paper.get("authors", []), "venue": paper.get("venue"), "year": paper.get("year"),
        "publication_date": paper.get("publicationDate"), "external_ids": paper.get("externalIds", {}),
        "semantic_scholar_url": paper.get("url"), "publication_types": paper.get("publicationTypes"),
        "citation_count": paper.get("citationCount"), "download_url": options[0]["url"],
        "download_source": options[0]["source"], "download_options": options,
    }


def candidate_key(paper: dict[str, Any]) -> str:
    external = paper.get("externalIds") or {}
    return str(
        paper.get("paperId")
        or external.get("DOI")
        or external.get("ArXiv")
        or str(paper.get("title") or "").strip().casefold()
    )


def build_result(anchor: dict[str, Any]) -> dict[str, Any]:
    log(f"Starting anchor: {anchor.get('title') or anchor_key(anchor)}")
    queries: list[dict[str, str]] = []
    candidates_by_key: dict[str, dict[str, Any]] = {}
    retrieval_counts: list[int] = []
    anchor_id = str(anchor.get("paper_id") or "")
    anchor_doi = str(anchor.get("doi") or "").lower()
    filtered: list[dict[str, Any]] = []
    options: list[list[dict[str, str]]] = []

    def validate_batch(positions: list[int], stage: str) -> None:
        if not positions:
            return
        log(f"{stage}: checking {len(positions)} candidates with {VALIDATION_WORKERS} workers")
        with ThreadPoolExecutor(max_workers=VALIDATION_WORKERS) as executor:
            futures = {
                executor.submit(downloadable_options, filtered[position]): position
                for position in positions
            }
            completed_count = 0
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                if not done:
                    log(f"{stage}: still waiting on servers; {completed_count}/{len(positions)} "
                        f"complete; {len(pending)} pending")
                    continue
                for future in done:
                    position = futures[future]
                    try:
                        options[position] = future.result()
                    except Exception as error:
                        log(f"Candidate {position + 1} validation failed: "
                            f"{type(error).__name__}: {error}")
                    completed_count += 1
                found = sum(bool(item) for item in options)
                log(f"{stage}: {completed_count}/{len(positions)} complete; "
                    f"{found} total downloadable")

    related: list[dict[str, Any]] = []
    query_round = 0
    while len(related) < MIN_RELATED_PAPERS and query_round < MAX_QUERY_ROUNDS:
        level = min(query_round, len(QUERY_HIERARCHY) - 1)
        hierarchy = QUERY_HIERARCHY[level]
        if query_round:
            log(
                f"Found {len(related)} downloadable papers; reformulating queries at "
                f"{hierarchy['name']} (round {query_round + 1}/{MAX_QUERY_ROUNDS}, "
                f"target: {MIN_RELATED_PAPERS})"
            )
        level_queries = generate_queries(
            anchor,
            level=level,
            previous_queries=queries,
            downloaded_count=len(related),
            round_number=query_round + 1,
        )
        queries.extend(level_queries)
        added_positions: list[int] = []
        for query in level_queries:
            retrieved = s2_search(query["query"])
            log(
                f"Semantic Scholar returned {len(retrieved)} candidates at "
                f"{hierarchy['name']} level"
            )
            retrieval_counts.append(len(retrieved))
            for paper in retrieved:
                key = candidate_key(paper)
                paper_doi = str((paper.get("externalIds") or {}).get("DOI") or "").lower()
                if (not key or key in candidates_by_key or str(paper.get("paperId") or "") == anchor_id
                        or (anchor_doi and paper_doi == anchor_doi)):
                    continue
                candidates_by_key[key] = paper
                filtered.append(paper)
                options.append([])
                added_positions.append(len(filtered) - 1)
        validate_batch(added_positions, f"{hierarchy['name']} PDF validation")
        related = [paper_for_output(paper, urls) for paper, urls in zip(filtered, options) if urls]
        query_round += 1
    if len(related) < MIN_RELATED_PAPERS:
        log(
            f"Stopped after {query_round} query-reformulation rounds with "
            f"{len(related)} downloadable papers (target: {MIN_RELATED_PAPERS})"
        )
    for rank, paper in enumerate(related, 1):
        paper["rank"] = rank
    return {
        "anchor_paper": anchor, "status": "ok", "search_queries": queries,
        "retrieved_per_query": retrieval_counts,
        "similarity_method": (
            "hierarchical narrow-to-broad claim-aware LLM queries + deduplicated "
            "Semantic Scholar search + open-access PDF validation"
        ),
        "requested_count_per_query": RESULT_COUNT, "minimum_related_target": MIN_RELATED_PAPERS,
        "query_rounds_used": query_round, "maximum_query_rounds": MAX_QUERY_ROUNDS,
        "deduplicated_candidate_count": len(filtered), "returned_count": len(related),
        "minimum_target_met": len(related) >= MIN_RELATED_PAPERS, "similar_papers": related,
    }


def save_checkpoint(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def print_statistics(results: list[dict[str, Any]]) -> None:
    successful = [item for item in results if item.get("status") == "ok"]
    counts = [len(item.get("similar_papers") or []) for item in successful]
    source_counts = Counter(
        paper.get("download_source", "unknown")
        for item in successful for paper in item.get("similar_papers") or []
    )
    total = sum(counts)
    print("\nFinal statistics")
    print(f"  Anchor papers saved: {len(results)}")
    print(f"  Anchor papers successfully searched: {len(successful)}")
    print(f"  Anchor papers with at least one related paper: {sum(count > 0 for count in counts)}")
    print(f"  Anchor papers with at least {MIN_RELATED_PAPERS} related papers: "
          f"{sum(count >= MIN_RELATED_PAPERS for count in counts)}")
    print(f"  Total downloadable related papers found: {total}")
    print(f"  Average related papers per successful anchor: {total / len(successful):.2f}" if successful else "  Average: 0.00")
    print(f"  Related-paper range: {min(counts, default=0)} to {max(counts, default=0)}")
    print(f"  Primary download sources: {dict(sorted(source_counts.items()))}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    records = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("downloaded_papers_claims.json must contain a JSON list")
    selected = records[args.start:args.start + args.limit if args.limit is not None else None]

    prior: list[dict[str, Any]] = []
    if args.output.exists():
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            prior = payload
    # Preserve every checkpoint record while retrying failures. Previously only
    # successful records were loaded, so the visible saved count went backwards
    # whenever the process restarted.
    by_key = {
        anchor_key(item.get("anchor_paper") or {}): item
        for item in prior if anchor_key(item.get("anchor_paper") or {})
    }
    completed_keys = {
        key for key, item in by_key.items()
        if item.get("status") == "ok"
        and int(item.get("returned_count") or 0) >= MIN_RELATED_PAPERS
    }
    for index, anchor in enumerate(selected, args.start + 1):
        key = anchor_key(anchor)
        if not key:
            log(f"[{index}/{len(records)}] skipped: anchor has no stable identity")
            continue
        if key in completed_keys:
            log(f"[{index}/{len(records)}] already complete: {anchor.get('title', key)}")
            continue
        log(f"[{index}/{len(records)}] processing: {anchor.get('title', key)}")
        try:
            result = build_result(anchor)
        except Exception as error:
            result = {"anchor_paper": anchor, "status": "error",
                      "error": f"{type(error).__name__}: {error}", "similar_papers": [], "returned_count": 0}
        by_key[key] = result
        ordered = [by_key[anchor_key(item)] for item in records if anchor_key(item) in by_key]
        save_checkpoint(args.output, ordered)
        log(f"[{index}/{len(records)}] {result['status']}: {anchor.get('title', key)}; "
            f"related papers={result.get('returned_count', 0)}")

    ordered = [by_key[anchor_key(item)] for item in records if anchor_key(item) in by_key]
    save_checkpoint(args.output, ordered)
    print_statistics(ordered)
    print(f"Saved running results to {args.output}")
    return 0 if all(item.get("status") == "ok" for item in ordered) else 1


if __name__ == "__main__":
    raise SystemExit(main())
