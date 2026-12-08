import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from litellm import completion


DEFAULT_INPUT_FILE = Path(__file__).with_name("downloaded_papers.json")
DEFAULT_OUTPUT_FILE = Path(__file__).with_name("downloaded_papers_claims.json")
LLM_MODEL = os.getenv("LITELLM_MODEL", "azure/gpt-4o")
CLAIM_EXTRACTION_RETRIES = max(int(os.getenv("CLAIM_EXTRACTION_RETRIES", "5")), 2)
MAX_TEXT_CHARS = max(int(os.getenv("CLAIM_MAX_TEXT_CHARS", "120000")), 1000)

SYSTEM_PROMPT = """You are a careful scientific reader.

DEFINITION
A "scientific claim" is a concise, declarative set of statements of a finding, result, or
methodological fact asserted by the authors. A valid scientific claim:
- can stand alone as a set of factual statements,
- is specific and empirically or theoretically verifiable,
- reflects the scope and conditions of the work when needed,
- does NOT refer to the paper, authors, or presentation (e.g., no "this paper", "we", "the authors").

INDEPENDENCE REQUIREMENT
Every claim must be fully self-contained and cross-reference resolved. This means:
- Do NOT use pronouns or shorthand that point back to the paper's own artifacts
  (e.g., no "the proposed method", "our model", "the introduced dataset", "the
  described framework", "the above approach", "the presented system").
- Instead, replace every such reference with its actual, fully-specified meaning.
  For example:
    BAD : "The proposed architecture achieves better accuracy than baselines."
    GOOD: "A transformer-based architecture with cross-modal attention achieves
           better accuracy than CNN baselines on image-text retrieval tasks."
- If an acronym or shorthand is defined in the paper (e.g., "BERT", "RAG", "our
  loss function L_adv"), expand or describe it within the claim so a reader who
  has never seen the paper can fully understand the claim without any additional
  context.
- Resolve ALL implicit references: domain, task, dataset type, model family,
  condition, or constraint mentioned elsewhere in the paper but relevant to
  the claim must be folded into the claim sentence itself.
- A claim is invalid if its meaning changes or becomes ambiguous when read in
  isolation, without access to the paper.

TASK:
Read the provided paper text and GENERATE (do not quote) the paper's core scientific claims.

OUTPUT RULES
- Write claims as factual statements, NOT as descriptions of what the paper does.
- Do NOT use phrases such as:
  "the paper proposes", "this work shows", "the authors introduce", "we demonstrate".
- Don't mention the numerical results of the paper as claim statement, instead focus on the conceptual findings, methods, or insights.
- Each claim must be EXACTLY ONE 'crisp' consolidated sentence covering all aspects of the claim.
- Each claim must satisfy the INDEPENDENCE REQUIREMENT above before being included.
- Return ONLY valid JSON in the following format:
  {
    "claims": [
      { "text": "<one claim>" },
      { "text": "<one claim>" }
    ]
  }
- Try to keep only one consolidated claim.
- If more claims are there in the paper: return maximum 5 claims.
- Return at least one scientific claim for every paper. If the paper's findings
  are unclear, derive the most defensible core methodological or scientific
  assertion from its abstract, methods, results, or conclusion.

END OF INSTRUCTIONS. Produce only the lines of claims as specified.
"""


def load_env_value(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value.strip().strip('"')
    here = Path(__file__).resolve().parent
    for env_file in (here / ".env", here.parent / ".env"):
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, separator, env_value = line.partition("=")
            if separator and key.strip() == name:
                return env_value.strip().strip('"')
    return None


def extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        import fitz

        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = "\n".join(page.get_text("text") for page in document)
        document.close()
    except ImportError:
        from PyPDF2 import PdfReader
        import io

        reader = PdfReader(io.BytesIO(pdf_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise ValueError("PDF contained no extractable text")
    return text[:MAX_TEXT_CHARS]


def normalize_claims(payload: Any) -> list[dict[str, str]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
        raise ValueError("LLM response must contain a claims list")
    claims = []
    for item in payload["claims"][:5]:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError("each claim must be an object with string text")
        text = " ".join(item["text"].split())
        if text:
            claims.append({"text": text})
    return claims


def extract_claims(text: str) -> list[dict[str, str]]:
    prompt = "The following is extracted text from one scientific paper.\n\n" + text
    last_error: Exception | None = None
    for attempt in range(1, CLAIM_EXTRACTION_RETRIES + 1):
        try:
            response = completion(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                api_key=load_env_value("AZURE_API_KEY") or load_env_value("AZURE_OPENAI_API_KEY"),
                api_base=load_env_value("AZURE_API_BASE"),
                api_version=load_env_value("AZURE_API_VERSION"),
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            claims = normalize_claims(json.loads(content))
            if not claims:
                raise ValueError("the model returned an empty claims list")
            return claims
        except (Exception) as error:
            last_error = error
            if attempt < CLAIM_EXTRACTION_RETRIES:
                print(
                    f"Claim extraction attempt {attempt}/{CLAIM_EXTRACTION_RETRIES} failed: "
                    f"{type(error).__name__}: {error}; retrying..."
                )
                time.sleep(attempt)
    raise RuntimeError(
        f"claim extraction failed after {CLAIM_EXTRACTION_RETRIES} attempts: {last_error}"
    ) from last_error


def process_paper(paper: dict[str, Any], pdf_path: Path) -> dict[str, Any]:
    """Extract claims from a local PDF while preserving all manifest fields."""
    result = dict(paper)
    result["claims"] = []
    if not pdf_path.is_file():
        result["claim_extraction"] = {
            "status": "skipped",
            "error": f"local PDF does not exist: {pdf_path}",
        }
        return result
    try:
        text = extract_pdf_text(pdf_path.read_bytes())
        result["claims"] = extract_claims(text)
        result["claim_extraction"] = {
            "status": "success",
            "text_characters_read": len(text),
            "claim_count": len(result["claims"]),
            "attempt_limit": CLAIM_EXTRACTION_RETRIES,
        }
    except Exception as error:
        result["claim_extraction"] = {
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }
    return result


def record_key(record: dict[str, Any]) -> str:
    """Return the stable identity used when resuming an interrupted run."""
    return str(record.get("paper_id") or record.get("doi") or record.get("pdf_path") or "")


def save_checkpoint(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically save after every paper so an interrupted run can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def has_extracted_claims(record: dict[str, Any]) -> bool:
    claims = record.get("claims")
    return (
        record.get("claim_extraction", {}).get("status") == "success"
        and isinstance(claims, list)
        and bool(claims)
        and all(isinstance(claim, dict) and str(claim.get("text") or "").strip() for claim in claims)
    )


def incomplete_papers(
    expected: list[dict[str, Any]], output_by_key: dict[str, dict[str, Any]]
) -> list[tuple[dict[str, Any], str]]:
    """Identify every requested paper without a successful, non-empty claim list."""
    incomplete: list[tuple[dict[str, Any], str]] = []
    for paper in expected:
        key = record_key(paper)
        result = output_by_key.get(key)
        if not key or result is None:
            incomplete.append((paper, "missing from output"))
        elif not has_extracted_claims(result):
            status = result.get("claim_extraction", {}).get("status", "unknown")
            error = result.get("claim_extraction", {}).get("error", "no non-empty claims")
            incomplete.append((paper, f"{status}: {error}"))
    return incomplete


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract claims from PDFs listed in downloaded_papers.json."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as input_file:
        records = json.load(input_file)
    if not isinstance(records, list):
        raise ValueError("downloaded_papers.json must contain a JSON list")
    selected = records[args.start : args.start + args.limit if args.limit is not None else None]

    # Successful records are checkpoints. Error/skipped records are retried on
    # the next invocation because a missing file or API outage may be temporary.
    completed: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        if isinstance(prior, dict):
            prior = prior.get("records", [])  # Backward-compatible old output.
        if isinstance(prior, list):
            completed = {
                record_key(item): item
                for item in prior
                if isinstance(item, dict)
                and has_extracted_claims(item)
                and record_key(item)
            }

    output_by_key = dict(completed)
    input_directory = args.input.resolve().parent
    for offset, paper in enumerate(selected):
        key = record_key(paper)
        if not key:
            print(f"Skipped manifest row {args.start + offset + 1}: no paper identity")
            continue
        if key in completed:
            # Refresh manifest metadata while retaining the extracted claims.
            output_by_key[key] = {**paper, "claims": completed[key].get("claims", []),
                                  "claim_extraction": completed[key]["claim_extraction"]}
            print(f"[{args.start + offset + 1}/{len(records)}] already complete: {paper.get('title', key)}")
            continue

        relative_pdf = str(paper.get("pdf_path") or "").strip()
        pdf_path = Path(relative_pdf)
        if not pdf_path.is_absolute():
            pdf_path = input_directory / pdf_path
        result = process_paper(paper, pdf_path)
        output_by_key[key] = result

        # Keep output in manifest order and save after every extraction attempt.
        ordered_output = [output_by_key[record_key(item)] for item in records if record_key(item) in output_by_key]
        save_checkpoint(args.output, ordered_output)
        status = result["claim_extraction"]["status"]
        print(f"[{args.start + offset + 1}/{len(records)}] {status}: {paper.get('title', key)}")

    ordered_output = [output_by_key[record_key(item)] for item in records if record_key(item) in output_by_key]
    save_checkpoint(args.output, ordered_output)
    successes = sum(has_extracted_claims(item) for item in ordered_output)
    with_claims = sum(bool(item.get("claims")) for item in ordered_output)
    print(f"Saved {len(ordered_output)} enriched records to {args.output} "
          f"({successes} successful extractions, {with_claims} with claims).")

    incomplete = incomplete_papers(selected, output_by_key)
    if incomplete:
        print(f"ERROR: claims were not extracted from {len(incomplete)} of {len(selected)} requested papers.")
        for paper, reason in incomplete[:20]:
            print(f"  - {paper.get('title') or record_key(paper) or '<unknown>'}: {reason}")
        if len(incomplete) > 20:
            print(f"  ... and {len(incomplete) - 20} more; inspect {args.output} for details.")
        return 1
    print(f"Verification passed: claims were extracted from all {len(selected)} requested papers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
