"""Download a diverse 500-paper retraction corpus (including prev_record.json)."""
from __future__ import annotations

import argparse, csv, json, os, re, time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
INPUT_FILE, PREVIOUS_FILE = HERE / "filtered_output.csv", HERE / "prev_record.json"
PDF_DIRECTORY = HERE / "downloaded_papers"
JSON_MANIFEST, CSV_MANIFEST = HERE / "downloaded_papers.json", HERE / "downloaded_papers.csv"
SKIPPED_MANIFEST = HERE / "skipped_papers.json"
TARGET_COUNT, MIN_CS_COUNT = 500, 50
S2_API = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "paperId,title,year,fieldsOfStudy,externalIds,openAccessPdf,url"
TIMEOUT, MAX_RETRIES = 45, 5


def api_key() -> str | None:
    value = os.getenv("S2_API_KEY") or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    if value:
        return value.strip().strip('"')
    for path in (HERE / ".env", HERE.parent / ".env"):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                name, sep, value = line.partition("=")
                if sep and name.strip() in {"S2_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"}:
                    return value.strip().strip('"')
    return None


def fetch(url: str, data: bytes | None = None, accept: str = "application/json") -> tuple[bytes, str]:
    headers = {"Accept": accept, "User-Agent": "retracted-paper-corpus/2.0"}
    if api_key() and url.startswith(S2_API): headers["x-api-key"] = api_key() or ""
    if data is not None: headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers)
    for attempt in range(MAX_RETRIES):
        try:
            with urlopen(request, timeout=TIMEOUT) as response:
                return response.read(), response.headers.get("Content-Type", "")
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == MAX_RETRIES - 1: raise
            delay = error.headers.get("Retry-After", "")
            time.sleep(float(delay) if delay.isdigit() else 2 ** attempt)
        except (URLError, TimeoutError, OSError):
            if attempt == MAX_RETRIES - 1: raise
            time.sleep(2 ** attempt)
    raise RuntimeError("request retry loop failed")


def s2_paper(identifier: str) -> dict[str, Any] | None:
    try:
        body, _ = fetch(f"{S2_API}/paper/{quote(identifier, safe='')}?fields={S2_FIELDS}")
        return json.loads(body)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError):
        return None


def s2_batch(ids: list[str]) -> list[dict[str, Any] | None]:
    output: list[dict[str, Any] | None] = []
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        # prev_record.json uses numeric Semantic Scholar Corpus IDs.
        request_ids = [f"CorpusId:{item}" if item.isdigit() else item for item in chunk]
        try:
            body, _ = fetch(f"{S2_API}/paper/batch?fields={S2_FIELDS}", json.dumps({"ids": request_ids}).encode())
            output.extend(json.loads(body))
        except (HTTPError, URLError, TimeoutError, OSError, ValueError):
            output.extend(s2_paper(request_id) for request_id in request_ids)
    return output


def domain(subjects: str) -> str:
    first = next((x.strip() for x in subjects.split(";") if x.strip()), "Unknown")
    return re.sub(r"^\([^)]*\)\s*", "", first).split(" - ", 1)[0] or "Unknown"


def is_cs(subjects: str, fields: Iterable[str] = ()) -> bool:
    return "computer science" in " ".join((subjects, *fields)).lower()


def pdf_urls(metadata: dict[str, Any]) -> list[tuple[str, str]]:
    urls: list[tuple[str, str]] = []
    oa = str((metadata.get("openAccessPdf") or {}).get("url") or "").strip()
    if oa.startswith(("http://", "https://")): urls.append(("semantic_scholar", oa))
    arxiv = str((metadata.get("externalIds") or {}).get("ArXiv") or "").strip()
    if arxiv: urls.append(("arxiv", f"https://arxiv.org/pdf/{quote(arxiv, safe='.')}.pdf"))
    return list(dict.fromkeys(urls))


def valid_pdf(path: Path) -> bool:
    try:
        with path.open("rb") as file: return path.stat().st_size > 1000 and file.read(5) == b"%PDF-"
    except OSError: return False


def download(metadata: dict[str, Any], path: Path) -> tuple[bool, str, str]:
    if valid_pdf(path): return True, "existing", ""
    errors = []
    for source, url in pdf_urls(metadata):
        try:
            body, kind = fetch(url, accept="application/pdf")
            if not body.startswith(b"%PDF-"):
                errors.append(f"{source}: {kind or 'non-PDF response'}"); continue
            part = path.with_suffix(".pdf.part")
            part.write_bytes(body); part.replace(path)
            return True, source, url
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            errors.append(f"{source}: {error}")
    return False, "", "; ".join(errors) or "No Semantic Scholar/arXiv PDF URL"


def safe_filename(paper_id: str, title: str) -> str:
    identity = re.sub(r"[^\w.-]+", "_", paper_id)[:40]
    clean = re.sub(r"[^\w.-]+", "_", title).strip("_.")[:80]
    return f"{identity}_{clean}.pdf"


def write_json_atomic(path: Path, value: Any) -> None:
    """Avoid a corrupt resume file if the process is interrupted while saving."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save(records: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> None:
    write_json_atomic(JSON_MANIFEST, records)
    write_json_atomic(SKIPPED_MANIFEST, skipped)
    columns = ["paper_id", "previous_record_id", "title", "year", "doi", "domain", "fields_of_study", "is_computer_science",
               "from_prev_record", "downloaded", "pdf_source", "pdf_url", "pdf_path", "error"]
    with CSV_MANIFEST.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns); writer.writeheader()
        for record in records:
            row = dict(record); row["fields_of_study"] = ";".join(row["fields_of_study"])
            writer.writerow(row)


def load_progress() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load only records whose downloaded PDF still exists and is valid."""
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    if JSON_MANIFEST.exists():
        payload = json.loads(JSON_MANIFEST.read_text(encoding="utf-8-sig"))
        for record in payload if isinstance(payload, list) else []:
            relative_path = str(record.get("pdf_path") or "")
            path = HERE / relative_path if relative_path else Path()
            if record.get("downloaded") and relative_path and valid_pdf(path):
                records.append(record)
            elif record.get("from_prev_record"):
                skipped.append(record)
    if SKIPPED_MANIFEST.exists():
        payload = json.loads(SKIPPED_MANIFEST.read_text(encoding="utf-8-sig"))
        if isinstance(payload, list):
            known = {str(item.get("previous_record_id") or "") for item in skipped}
            skipped.extend(item for item in payload if str(item.get("previous_record_id") or "") not in known)
    return records, skipped


def record_for(metadata: dict[str, Any], row: dict[str, str] | None, previous: bool) -> dict[str, Any]:
    row, fields = row or {}, metadata.get("fieldsOfStudy") or []
    title, paper_id = str(metadata.get("title") or row.get("Title") or "Untitled"), str(metadata.get("paperId") or "")
    doi = str((metadata.get("externalIds") or {}).get("DOI") or row.get("OriginalPaperDOI") or "")
    broad_domain = domain(row.get("Subject", "")) if row else (str(fields[0]) if fields else "Unknown")
    path = PDF_DIRECTORY / safe_filename(paper_id or "unknown", title)
    ok, source, detail = download(metadata, path)
    return {"paper_id": paper_id, "previous_record_id": "", "title": title, "year": metadata.get("year"), "doi": doi,
            "domain": broad_domain, "fields_of_study": fields, "is_computer_science": is_cs(row.get("Subject", ""), fields),
            "from_prev_record": previous, "downloaded": ok, "pdf_source": source,
            "pdf_url": detail if ok else "", "pdf_path": str(path.relative_to(HERE)) if ok else "",
            "error": "" if ok else detail}


def ordered_candidates(rows: list[dict[str, str]]) -> Iterable[dict[str, str]]:
    """CS first to guarantee the quota, then domain round-robin for diversity."""
    cs_rows = [row for row in rows if is_cs(row.get("Subject", ""))]
    yielded = {id(row) for row in cs_rows}
    yield from cs_rows
    groups: dict[str, deque[dict[str, str]]] = defaultdict(deque)
    for row in rows:
        if id(row) not in yielded: groups[domain(row.get("Subject", ""))].append(row)
    active = deque(sorted(groups))
    while active:
        name = active.popleft(); yield groups[name].popleft()
        if groups[name]: active.append(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=TARGET_COUNT)
    parser.add_argument("--min-cs", type=int, default=MIN_CS_COUNT)
    args = parser.parse_args()
    if args.target < 1 or not 0 <= args.min_cs <= args.target: parser.error("invalid target/min-cs")
    previous = json.loads(PREVIOUS_FILE.read_text(encoding="utf-8-sig"))
    if not isinstance(previous, dict): raise ValueError("prev_record.json must be keyed by Semantic Scholar ID")
    if len(previous) > args.target: raise ValueError("previous records exceed target")
    with INPUT_FILE.open(encoding="utf-8-sig", newline="") as file: rows = list(csv.DictReader(file))
    PDF_DIRECTORY.mkdir(exist_ok=True)
    records, skipped = load_progress()
    # A previous paper is complete when it was downloaded or explicitly found unavailable.
    completed_previous = {str(r.get("previous_record_id") or "") for r in records + skipped}
    pending_previous = [paper_id for paper_id in previous if paper_id not in completed_previous]
    seen_ids = {str(r.get("paper_id") or "") for r in records if r.get("paper_id")}
    seen_dois = {str(r.get("doi") or "").lower() for r in records if r.get("doi")}
    print(f"Resuming with {len(records)} downloaded papers; {len(pending_previous)} previous papers remain to check.")
    for supplied_id, metadata in zip(pending_previous, s2_batch(pending_previous)):
        metadata = metadata or {"paperId": supplied_id, **previous[supplied_id]}
        record = record_for(metadata, None, True); record["previous_record_id"] = supplied_id
        if record["downloaded"]:
            records.append(record); seen_ids.add(record["paper_id"] or supplied_id)
            if record["doi"]: seen_dois.add(record["doi"].lower())
            result = "downloaded"
        else:
            skipped.append(record)
            result = "skipped (not downloadable)"
        save(records, skipped)
        print(f"[{len(records)}/{args.target}] previous {supplied_id}: {result}")
    cs_count = sum(record["is_computer_science"] for record in records)
    for row in ordered_candidates(rows):
        if len(records) >= args.target and cs_count >= args.min_cs: break
        doi = row.get("OriginalPaperDOI", "").strip()
        if not doi or doi.lower() in seen_dois: continue
        metadata = s2_paper(f"DOI:{doi}")
        if not metadata or not pdf_urls(metadata) or str(metadata.get("paperId") or "") in seen_ids: continue
        candidate_cs = is_cs(row.get("Subject", ""), metadata.get("fieldsOfStudy") or [])
        if args.target - len(records) <= max(0, args.min_cs - cs_count) and not candidate_cs: continue
        record = record_for(metadata, row, False)
        if not record["downloaded"]: print(f"Skipped failed download: {record['title']}"); continue
        records.append(record); seen_ids.add(record["paper_id"]); seen_dois.add(doi.lower())
        cs_count += record["is_computer_science"]; save(records, skipped)
        print(f"[{len(records)}/{args.target}] {record['domain']}: {record['title']}")
    save(records, skipped)
    if len(records) != args.target or cs_count < args.min_cs:
        raise RuntimeError(f"Incomplete: {len(records)}/{args.target}, CS {cs_count}/{args.min_cs}. Re-run to resume.")
    print(f"Complete: {len(records)} PDFs ({cs_count} CS); {len(skipped)} unavailable papers skipped.")


if __name__ == "__main__": main()
