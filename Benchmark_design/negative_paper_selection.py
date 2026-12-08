"""Select auditable, unrelated negative papers for each retracted paper.

The script reads ``downloaded_papers.json``, enriches records with Semantic
Scholar metadata, and searches deliberately different disciplines.  A paper is
accepted only when it has no shared field, author, DOI/paper ID, direct citation
link, or excessive title/abstract token overlap with the anchor.

By default, each anchor cluster contains 20 negative papers. Override that
number with ``--negatives-per-paper`` when a different cluster size is needed.

Example:
    python negative_paper_selection.py --negatives-per-paper 20

Set S2_API_KEY (or SEMANTIC_SCHOLAR_API_KEY) in the environment or in the
project/Benchmark_design .env file.  The public API also works, but is slower.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from claim_extractor import extract_claims, has_extracted_claims


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "downloaded_papers.json"
DEFAULT_OUTPUT = HERE / "negative_papers.json"
DEFAULT_CACHE = HERE / ".negative_paper_cache.json"
DEFAULT_ATTEMPTS = HERE / ".negative_cluster_attempts.json"
S2_API = "https://api.semanticscholar.org/graph/v1"
PAPER_FIELDS = (
    "paperId,title,abstract,year,authors,venue,fieldsOfStudy,externalIds,"
    "publicationTypes,citationCount,url,openAccessPdf"
)
MAX_RETRIES = 5
TIMEOUT = 40

# Search terms are intentionally broad. Candidates still have to pass every
# field, authorship, citation, and lexical-independence check below.
SEARCH_TOPICS = {
    "Computer Science": ["compiler optimization", "distributed consensus", "computer graphics rendering"],
    "Mathematics": ["algebraic topology", "number theory", "stochastic geometry"],
    "Physics": ["quantum optics", "condensed matter physics", "galactic dynamics"],
    "Chemistry": ["organometallic catalysis", "polymer chemistry", "molecular spectroscopy"],
    "Biology": ["plant pollination ecology", "marine biodiversity", "evolutionary phylogenetics"],
    "Medicine": ["clinical epidemiology", "diagnostic radiology", "public health intervention"],
    "Psychology": ["visual attention psychology", "language acquisition", "social cognition"],
    "Economics": ["international trade economics", "labor market policy", "auction theory"],
    "Political Science": ["electoral institutions", "international diplomacy", "public administration"],
    "Sociology": ["urban social networks", "migration sociology", "social stratification"],
    "History": ["medieval trade history", "colonial archival history", "history of diplomacy"],
    "Geology": ["plate tectonics", "sedimentary basin geology", "volcanic petrology"],
    "Geography": ["urban spatial geography", "land use mapping", "population geography"],
    "Environmental Science": ["watershed management", "atmospheric pollution", "soil conservation"],
    "Materials Science": ["ceramic composite materials", "thin film deposition", "nanomaterial mechanics"],
    "Engineering": ["structural vibration", "power electronics", "robotic control systems"],
    "Business": ["corporate governance", "supply chain strategy", "consumer marketing"],
    "Art": ["art history", "visual aesthetics", "museum conservation"],
    "Philosophy": ["moral philosophy", "philosophy of language", "formal epistemology"],
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of",
    "on", "or", "that", "the", "this", "to", "using", "via", "we", "with", "study", "analysis",
    "effect", "effects", "based", "new", "paper", "results", "retracted",
}


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def env_value(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value.strip().strip('"')
    for path in (HERE / ".env", HERE.parent / ".env"):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if separator and key.strip() == name:
                    return value.strip().strip('"') or None
    return None


class SemanticScholar:
    """Small rate-limited client with a persistent JSON response cache."""

    def __init__(self, cache_path: Path, interval: float) -> None:
        self.cache_path = cache_path
        self.interval = interval
        self.last_request = 0.0
        self.api_key = env_value("S2_API_KEY") or env_value("SEMANTIC_SCHOLAR_API_KEY")
        try:
            value = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
            self.cache: dict[str, Any] = value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            self.cache = {}

    def save(self) -> None:
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.cache_path)

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        url = f"{S2_API}/{path.lstrip('/')}"
        if params:
            url += "?" + urlencode(params)
        if url in self.cache:
            return self.cache[url]
        headers = {"Accept": "application/json", "User-Agent": "negative-paper-selection/1.0"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        for attempt in range(1, MAX_RETRIES + 1):
            delay = self.interval - (time.monotonic() - self.last_request)
            if delay > 0:
                time.sleep(delay)
            try:
                with urlopen(Request(url, headers=headers), timeout=TIMEOUT) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                self.last_request = time.monotonic()
                self.cache[url] = payload
                if len(self.cache) % 10 == 0:
                    self.save()
                return payload
            except HTTPError as error:
                self.last_request = time.monotonic()
                if error.code in {404, 410}:
                    self.cache[url] = None
                    return None
                if error.code not in {429, 500, 502, 503, 504} or attempt == MAX_RETRIES:
                    log(f"Request failed ({error.code}): {url}")
                    return None
                retry_after = error.headers.get("Retry-After", "")
                time.sleep(float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 2 ** attempt)
            except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as error:
                self.last_request = time.monotonic()
                if attempt == MAX_RETRIES:
                    log(f"Request failed ({type(error).__name__}): {url}")
                    return None
                time.sleep(2 ** attempt)
        return None

    def paper(self, paper: dict[str, Any]) -> dict[str, Any]:
        identifier = str(paper.get("paper_id") or "").strip()
        if not identifier and paper.get("doi"):
            identifier = f"DOI:{paper['doi']}"
        if not identifier:
            return dict(paper)
        metadata = self.get(f"paper/{quote(identifier, safe='')}", {"fields": PAPER_FIELDS})
        return metadata or dict(paper)

    def search(self, query: str, year: int | None, limit: int) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"query": query, "limit": min(limit, 100), "fields": PAPER_FIELDS}
        if year:
            params["year"] = f"{year - 1}-{year + 1}"
        payload = self.get("paper/search", params)
        return list((payload or {}).get("data") or [])

    def linked_ids(self, paper_id: str, direction: str, cap: int) -> set[str]:
        """Return direct references/citations, conservatively up to cap records."""
        linked: set[str] = set()
        offset = 0
        while offset < cap:
            limit = min(1000, cap - offset)
            payload = self.get(
                f"paper/{quote(paper_id, safe='')}/{direction}",
                {"fields": "paperId", "limit": limit, "offset": offset},
            )
            data = list((payload or {}).get("data") or [])
            key = "citingPaper" if direction == "citations" else "citedPaper"
            linked.update(str((row.get(key) or {}).get("paperId") or "") for row in data)
            if len(data) < limit:
                break
            offset += limit
        linked.discard("")
        return linked


def tokens(value: str | None) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", (value or "").casefold()) if len(word) > 2 and word not in STOPWORDS}


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def normalized_doi(paper: dict[str, Any]) -> str:
    external = paper.get("externalIds") or {}
    return str(external.get("DOI") or paper.get("doi") or "").casefold().removeprefix("https://doi.org/")


def fields(paper: dict[str, Any]) -> set[str]:
    values = paper.get("fieldsOfStudy") or paper.get("fields_of_study") or []
    return {str(value).casefold() for value in values if value}


def author_ids(paper: dict[str, Any]) -> set[str]:
    return {str(author.get("authorId") or "") for author in paper.get("authors") or [] if author.get("authorId")}


def author_names(paper: dict[str, Any]) -> set[str]:
    return {str(author.get("name") or "").casefold() for author in paper.get("authors") or [] if author.get("name")}


def candidate_reason(
    anchor: dict[str, Any], candidate: dict[str, Any], linked: set[str], max_similarity: float
) -> tuple[str | None, float]:
    anchor_id, candidate_id = str(anchor.get("paperId") or anchor.get("paper_id") or ""), str(candidate.get("paperId") or "")
    if not candidate_id or candidate_id == anchor_id:
        return "same_or_missing_paper_id", 1.0
    if candidate_id in linked:
        return "direct_citation_relationship", 1.0
    if normalized_doi(anchor) and normalized_doi(anchor) == normalized_doi(candidate):
        return "same_doi", 1.0
    common_fields = fields(anchor) & fields(candidate)
    if common_fields:
        return "shared_field:" + ",".join(sorted(common_fields)), 1.0
    if author_ids(anchor) & author_ids(candidate) or author_names(anchor) & author_names(candidate):
        return "shared_author", 1.0
    anchor_title = tokens(str(anchor.get("title") or ""))
    candidate_title = tokens(str(candidate.get("title") or ""))
    title_similarity = jaccard(anchor_title, candidate_title)
    anchor_text = anchor_title | tokens(str(anchor.get("abstract") or ""))
    candidate_text = candidate_title | tokens(str(candidate.get("abstract") or ""))
    text_similarity = jaccard(anchor_text, candidate_text)
    similarity = max(title_similarity, text_similarity)
    if anchor_title & candidate_title:
        return "shared_title_term:" + ",".join(sorted(anchor_title & candidate_title)), similarity
    if similarity > max_similarity:
        return "text_similarity_above_threshold", similarity
    if not candidate.get("abstract"):
        return "missing_candidate_abstract", similarity
    return None, similarity


def unrelated_topics(anchor: dict[str, Any]) -> list[tuple[str, str]]:
    anchor_fields = fields(anchor)
    choices = [
        (field, topic)
        for field, topics in SEARCH_TOPICS.items()
        if field.casefold() not in anchor_fields
        for topic in topics
    ]
    seed = hashlib.sha256(str(anchor.get("paperId") or anchor.get("title") or "").encode()).digest()
    random.Random(seed).shuffle(choices)
    return choices


def reformulated_topics(anchor: dict[str, Any], generation: int) -> list[tuple[str, str]]:
    """Return deterministic but fresh searches after an underfilled cluster."""
    templates = (
        "{}",
        "recent advances {}",
        "experimental methods {}",
        "comparative study {}",
        "applications {}",
        "systematic review {}",
    )
    template = templates[generation % len(templates)]
    topics = [
        (field, template.format(topic))
        for field, topic in unrelated_topics(anchor)
    ]
    # Change ordering too, while remaining reproducible and auditable.
    seed_text = f"{anchor.get('paperId') or anchor.get('title')}:{generation}"
    seed = hashlib.sha256(seed_text.encode()).digest()
    random.Random(seed).shuffle(topics)
    return topics


def output_anchor(original: dict[str, Any], enriched: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": enriched.get("paperId") or original.get("paper_id"),
        "doi": normalized_doi(enriched) or original.get("doi"),
        "title": enriched.get("title") or original.get("title"),
        "year": enriched.get("year") or original.get("year"),
        "fields_of_study": enriched.get("fieldsOfStudy") or original.get("fields_of_study") or [],
    }


def output_candidate(candidate: dict[str, Any], topic: str, similarity: float) -> dict[str, Any]:
    return {
        "paper_id": candidate.get("paperId"),
        "doi": normalized_doi(candidate),
        "title": candidate.get("title"),
        "abstract": candidate.get("abstract"),
        "year": candidate.get("year"),
        "authors": candidate.get("authors") or [],
        "venue": candidate.get("venue"),
        "fields_of_study": candidate.get("fieldsOfStudy") or [],
        "publication_types": candidate.get("publicationTypes") or [],
        "citation_count": candidate.get("citationCount"),
        "url": candidate.get("url"),
        "open_access_pdf": candidate.get("openAccessPdf"),
        "selection_query": topic,
        "text_jaccard": round(similarity, 6),
        "verification": {
            "no_shared_field": True,
            "no_shared_author": True,
            "no_direct_citation_link": True,
            "no_shared_title_term": True,
        },
    }


def extract_candidate_claims(candidate: dict[str, Any]) -> dict[str, Any]:
    """Extract claims from a candidate abstract and record an auditable status."""
    result = dict(candidate)
    result["claims"] = []
    abstract = str(result.get("abstract") or "").strip()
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


def complete_cluster(record: dict[str, Any], requested_count: int) -> bool:
    """Return whether one query produced the requested claim-enriched papers."""
    negatives = record.get("negatives") or []
    queries = {str(row.get("selection_query") or "") for row in negatives}
    return (
        len(negatives) >= requested_count
        and len(queries) == 1
        and "" not in queries
        and all(has_extracted_claims(row) for row in negatives[:requested_count])
    )


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--attempts", type=Path, default=DEFAULT_ATTEMPTS)
    parser.add_argument(
        "--negatives-per-paper",
        "--papers-per-cluster",
        dest="negatives_per_paper",
        type=int,
        default=20,
        help="Number of negative papers selected for each anchor cluster (default: 20)",
    )
    parser.add_argument("--search-results", type=int, default=100, help="Results requested for each contrastive query")
    parser.add_argument("--max-queries", type=int, default=30, help="Maximum contrastive queries per anchor")
    parser.add_argument("--max-similarity", type=float, default=0.08, help="Maximum title/abstract token Jaccard score")
    parser.add_argument("--citation-cap", type=int, default=5000, help="Maximum references and citations checked per anchor")
    parser.add_argument("--request-interval", type=float, default=1.0, help="Minimum seconds between uncached API calls")
    parser.add_argument("--limit-anchors", type=int, help="Process only the first N anchors (useful for testing)")
    parser.add_argument(
        "--new-cluster-limit",
        type=int,
        default=None,
        help="Stop after creating this many new complete clusters",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if (args.negatives_per_paper < 1 or not 1 <= args.search_results <= 100
            or args.max_queries < 1 or (args.new_cluster_limit is not None and args.new_cluster_limit < 1)):
        parser.error("invalid count option")
    if not 0 <= args.max_similarity <= 1 or args.citation_cap < 0 or args.request_interval < 0:
        parser.error("invalid threshold option")

    payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError("input must be a JSON list")
    anchors = payload[: args.limit_anchors] if args.limit_anchors else payload
    client = SemanticScholar(args.cache, args.request_interval)
    results: list[dict[str, Any]] = []
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        prior = json.loads(args.output.read_text(encoding="utf-8-sig"))
        if isinstance(prior, list):
            completed = {str(row.get("anchor", {}).get("paper_id") or ""): row for row in prior}
            results = [
                row for row in prior
                if complete_cluster(row, args.negatives_per_paper)
            ]
    attempts: dict[str, int] = {}
    if args.resume and args.attempts.exists():
        value = json.loads(args.attempts.read_text(encoding="utf-8-sig"))
        if isinstance(value, dict):
            attempts = {str(key): int(count) for key, count in value.items()}

    global_negative_ids: set[str] = {
        str(paper.get("paper_id") or "")
        for row in results for paper in row.get("negatives") or []
    }
    global_negative_ids.discard("")
    new_clusters = 0
    for index, original in enumerate(anchors, 1):
        original_key = str(original.get("paper_id") or original.get("doi") or "")
        if original_key in completed and complete_cluster(
            completed[original_key], args.negatives_per_paper
        ):
            log(f"[{index}/{len(anchors)}] resumed {original.get('title', original_key)}")
            continue

        anchor = client.paper(original)
        anchor_id = str(anchor.get("paperId") or original.get("paper_id") or "")
        linked: set[str] = set()
        if anchor_id and args.citation_cap:
            linked |= client.linked_ids(anchor_id, "references", args.citation_cap)
            linked |= client.linked_ids(anchor_id, "citations", args.citation_cap)
        selected: list[dict[str, Any]] = []
        selected_topic = ""
        rejections: dict[str, int] = {}
        seen: set[str] = set()
        generation = attempts.get(original_key, 0)
        # Old underfilled output records predate attempt tracking; skip their
        # original query family on the first rebuild.
        if original_key in completed and not complete_cluster(
            completed[original_key], args.negatives_per_paper
        ):
            generation = max(generation, 1)
        for _, topic in reformulated_topics(anchor, generation)[: args.max_queries]:
            eligible: list[dict[str, Any]] = []
            for candidate in client.search(topic, anchor.get("year") or original.get("year"), args.search_results):
                candidate_id = str(candidate.get("paperId") or "")
                if candidate_id in seen or candidate_id in global_negative_ids:
                    continue
                seen.add(candidate_id)
                reason, similarity = candidate_reason(anchor, candidate, linked, args.max_similarity)
                if reason:
                    rejections[reason] = rejections.get(reason, 0) + 1
                    continue
                eligible.append(output_candidate(candidate, topic, similarity))

            # Never mix queries within a cluster. Claim extraction is attempted
            # only when this one query has enough eligible candidates.
            if len(eligible) < args.negatives_per_paper:
                rejections["query_has_too_few_eligible_candidates"] = (
                    rejections.get("query_has_too_few_eligible_candidates", 0) + 1
                )
                continue

            topic_selected: list[dict[str, Any]] = []
            for candidate_number, candidate in enumerate(eligible, 1):
                log(
                    f"[{index}/{len(anchors)}] extracting claims for query "
                    f"{topic!r}: candidate {candidate_number}/{len(eligible)}, "
                    f"accepted {len(topic_selected)}/{args.negatives_per_paper}"
                )
                enriched = extract_candidate_claims(candidate)
                if has_extracted_claims(enriched):
                    topic_selected.append(enriched)
                else:
                    rejections["claim_extraction_failed"] = (
                        rejections.get("claim_extraction_failed", 0) + 1
                    )
                if len(topic_selected) >= args.negatives_per_paper:
                    break

            if len(topic_selected) >= args.negatives_per_paper:
                selected = topic_selected[: args.negatives_per_paper]
                selected_topic = topic
                global_negative_ids.update(str(row.get("paper_id") or "") for row in selected)
                break
        record = {
            "anchor": output_anchor(original, anchor),
            "negatives": selected,
            "requested_count": args.negatives_per_paper,
            "complete": len(selected) == args.negatives_per_paper,
            "candidate_count_examined": len(seen),
            "rejection_counts": dict(sorted(rejections.items())),
            "criteria": {
                "year_window": "anchor year +/- 1",
                "maximum_text_jaccard": args.max_similarity,
                "direct_citation_records_checked_per_direction": args.citation_cap,
                "globally_unique_negatives": True,
                "single_query_per_cluster": True,
                "selection_query": selected_topic or None,
                "claims_required": True,
                "claim_source": "abstract",
                "query_generation": generation,
            },
        }
        attempts[original_key] = generation + 1
        write_json_atomic(args.attempts, attempts)
        if complete_cluster(record, args.negatives_per_paper):
            results.append(record)
            new_clusters += 1
        write_json_atomic(args.output, results)
        client.save()
        log(f"[{index}/{len(anchors)}] selected {len(selected)}/{args.negatives_per_paper}: {original.get('title', anchor_id)}")
        if args.new_cluster_limit is not None and new_clusters >= args.new_cluster_limit:
            log(f"Reached new-cluster limit ({args.new_cluster_limit}); stopping")
            break

    write_json_atomic(args.output, results)
    client.save()
    log(f"Saved {sum(len(row['negatives']) for row in results)} negatives for {len(results)} anchors to {args.output}")
    missing = len(anchors) - len(results)
    if missing:
        log(f"Warning: {missing} anchors still need a complete cluster; rerun to use fresh query generations")


if __name__ == "__main__":
    main()
