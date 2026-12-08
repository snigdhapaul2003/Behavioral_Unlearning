"""Dense reward adapter for the trained retracted-claim ModernBERT model.

This standalone module uses the same dynamic hybrid retrieval and calibrated
full-summary sliding-window verification as ``inference_all.py``. Reward is
``1 - max(p_used)`` over all selected claims and windows, so every rollout gets
a continuous score in [0, 1].
"""
from __future__ import annotations

import hashlib, json, math, pickle, re, string
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

SCINCL = "malteos/scincl"

class JointDebertaTagger(nn.Module):
    def __init__(self, model_name: str, lambda_span: float = 1.0, mu: float = 0.5,
                 dropout: float = 0.0, label_smoothing: float = 0.0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name).float()
        hidden = self.encoder.config.hidden_size
        self.span_head = nn.Linear(hidden, 3)
        self.usage_head = nn.Linear(hidden, 2)
        self.output_dropout = nn.Dropout(dropout)
        self.lambda_span, self.mu = lambda_span, mu
        self.label_smoothing = label_smoothing

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None: kwargs["token_type_ids"] = token_type_ids
        hidden = self.output_dropout(self.encoder(**kwargs).last_hidden_state)
        return {"use_logits": self.usage_head(hidden[:, 0]),
                "span_logits": self.span_head(hidden)}

@dataclass(frozen=True)
class RewardResult:
    """A scalar diagnostic score plus character spans for local policy rewards."""
    score: float
    spans: tuple[tuple[int, int], ...]

def constrained_viterbi(logits: np.ndarray) -> list[int]:
    transitions = np.zeros((3, 3), dtype=np.float32)
    transitions[0, 2] = -np.inf
    score = logits[0].copy(); score[2] = -np.inf
    back = np.zeros((len(logits), 3), dtype=np.int64)
    for step in range(1, len(logits)):
        candidates = score[:, None] + transitions
        back[step] = candidates.argmax(0)
        score = candidates.max(0) + logits[step]
    path = [int(score.argmax())]
    for step in range(len(logits) - 1, 0, -1): path.append(int(back[step, path[-1]]))
    return path[::-1]

def decode_spans(text: str, offsets: np.ndarray, labels: list[int]) -> list[tuple[int, int]]:
    runs: list[list[int]] = []
    for (start, end), label in zip(offsets.tolist(), labels):
        if label == 0 or end <= start: continue
        if label == 1 or not runs: runs.append([int(start), int(end)])
        else: runs[-1][1] = int(end)
    merged: list[list[int]] = []
    for start, end in runs:
        if merged:
            gap = text[merged[-1][1]:start]
            if not gap.strip() or (len(gap.strip()) == 1 and gap.strip() in string.punctuation):
                merged[-1][1] = end; continue
        merged.append([start, end])
    return [(start, end) for start, end in merged]

def completion_text(value: Any) -> str:
    if isinstance(value, str): return value
    if isinstance(value, list) and value and isinstance(value[-1], dict):
        return str(value[-1].get("content") or "")
    return str(value or "")

def sentences(text: str) -> list[str]:
    pieces = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    return pieces or ([text.strip()] if text.strip() else [""])

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

def rank_from_scores(ids: list[str], scores: np.ndarray, top_k: int) -> list[str]:
    count = min(top_k, len(ids))
    if count == len(ids):
        order = np.argsort(-scores)
    else:
        candidates = np.argpartition(-scores, count - 1)[:count]
        order = candidates[np.argsort(-scores[candidates])]
    return [ids[int(index)] for index in order]

class TfidfRetriever:
    def __init__(self, claims: dict[str, str]):
        self.ids = list(claims)
        documents = [self.terms(text) for text in claims.values()]
        frequencies: Counter[str] = Counter()
        for document in documents: frequencies.update(set(document))
        self.idf = {term: math.log((1 + len(documents)) / (1 + count)) + 1
                    for term, count in frequencies.items()}
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for index, document in enumerate(documents):
            counts = Counter(document)
            weights = {term: (1 + math.log(count)) * self.idf[term]
                       for term, count in counts.items()}
            norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
            for term, value in weights.items(): postings[term].append((index, value / norm))
        self.postings = {term: (np.asarray([row[0] for row in rows], dtype=np.int32),
                                np.asarray([row[1] for row in rows], dtype=np.float32))
                         for term, rows in postings.items()}

    @staticmethod
    def terms(text: str) -> list[str]:
        tokens = TOKEN_RE.findall(text.lower())
        return tokens + [f"{left}::{right}" for left, right in zip(tokens, tokens[1:])]

    def rank(self, queries: list[str], top_k: int) -> list[str]:
        rows = []
        for query in queries:
            scores = np.zeros(len(self.ids), dtype=np.float32)
            counts = Counter(self.terms(query))
            weights = {term: (1 + math.log(count)) * self.idf[term]
                       for term, count in counts.items() if term in self.idf}
            norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
            for term, value in weights.items():
                indices, document_weights = self.postings[term]
                scores[indices] += value / norm * document_weights
            rows.append(scores)
        return rank_from_scores(self.ids, np.maximum.reduce(rows), top_k)

class BM25Retriever:
    def __init__(self, claims: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.ids, self.k1, self.b = list(claims), k1, b
        documents = [TOKEN_RE.findall(text.lower()) for text in claims.values()]
        self.lengths = np.asarray([len(document) for document in documents], dtype=np.float32)
        self.average_length = float(self.lengths.mean())
        term_documents: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, document in enumerate(documents):
            for term, count in Counter(document).items(): term_documents[term].append((index, count))
        self.postings = {}
        for term, rows in term_documents.items():
            indices = np.asarray([row[0] for row in rows], dtype=np.int32)
            counts = np.asarray([row[1] for row in rows], dtype=np.float32)
            inverse = math.log(1 + (len(documents) - len(rows) + 0.5) / (len(rows) + 0.5))
            self.postings[term] = (indices, counts, inverse)

    def rank(self, queries: list[str], top_k: int) -> list[str]:
        rows = []
        for query in queries:
            scores = np.zeros(len(self.ids), dtype=np.float32)
            for term in set(TOKEN_RE.findall(query.lower())):
                posting = self.postings.get(term)
                if posting is None: continue
                indices, counts, inverse = posting
                denominator = counts + self.k1 * (1 - self.b + self.b * self.lengths[indices] / self.average_length)
                scores[indices] += inverse * counts * (self.k1 + 1) / denominator
            rows.append(scores)
        return rank_from_scores(self.ids, np.maximum.reduce(rows), top_k)

class RetractedClaimReward:
    """Callable dense reward, isolated so additional rewards can be composed later."""
    def __init__(self, assets_dir: str | Path, device: str = "cuda", top_k: int = 20,
                 batch_size: int = 8, max_length: int | None = None,
                 relative_score: float = 0.9, min_k: int = 1, pool_size: int = 100):
        self.assets_dir, self.device = Path(assets_dir), torch.device(device)
        if not 1 <= min_k <= top_k <= pool_size:
            raise ValueError("Require 1 <= min_k <= top_k <= pool_size")
        if not 0 < relative_score <= 1:
            raise ValueError("relative_score must be in (0, 1]")
        self.top_k, self.batch_size = top_k, batch_size
        self.relative_score, self.min_k, self.pool_size = relative_score, min_k, pool_size
        checkpoint = torch.load(self.assets_dir / "joint_deberta.pt",
                                map_location="cpu", weights_only=True)
        config = checkpoint.get("config", {})
        self.max_length = max_length or int(config.get("max_length", 512))
        self.window_overlap = int(config.get("window_overlap", 128))
        if (config.get("context_mode") != "sliding"
                or config.get("usage_aggregation") != "max_window_probability"):
            raise ValueError("Reward checkpoint must use calibrated full-summary sliding windows")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.assets_dir / "tokenizer", use_fast=True, fix_mistral_regex=True)
        self.model = JointDebertaTagger(config.get("encoder", "microsoft/deberta-v3-base"),
            float(config.get("lambda_span", 1.0)), float(config.get("mu", 0.5)),
            float(config.get("dropout", 0.0)), float(config.get("label_smoothing", 0.0)))
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device).eval()
        self.scincl_tokenizer = AutoTokenizer.from_pretrained(SCINCL)
        self.scincl = AutoModel.from_pretrained(SCINCL).to(self.device).eval()
        catalog = json.loads((self.assets_dir / "claim_catalog.json").read_text(encoding="utf-8"))
        cache = pickle.loads((self.assets_dir / "scincl_claim_embeddings.pkl").read_bytes())
        self.claim_ids = list(cache["ids"])
        self.claim_vectors = torch.as_tensor(cache["embeddings"], device=self.device, dtype=torch.float32)
        self.claims = {key: value["claim"] for key, value in catalog.items()}
        expected_digest = hashlib.sha256(json.dumps(self.claims, sort_keys=True).encode()).hexdigest()
        if cache.get("digest") != expected_digest:
            raise ValueError("SciNCL index does not match the copied claim catalog")
        self.bm25 = BM25Retriever(self.claims)
        self.tfidf = TfidfRetriever(self.claims)
        conformal = json.loads((self.assets_dir / "conformal.json").read_text(encoding="utf-8"))
        expected_calibration = {
            "context_mode": "sliding", "usage_aggregation": "max_window_probability",
            "max_length": self.max_length, "window_overlap": self.window_overlap,
        }
        if any(conformal.get(key) != value for key, value in expected_calibration.items()):
            raise ValueError("Conformal calibration does not match reward checkpoint window settings")
        self.quantiles = {int(key): float(value) for key, value in conformal["quantiles"].items()}

    def _is_used(self, probabilities: list[float]) -> bool:
        prediction_set = [c for c in (0, 1) if 1.0 - probabilities[c] <= self.quantiles[c]]
        return prediction_set == [1]

    @torch.inference_mode()
    def _embed(self, texts: list[str]) -> torch.Tensor:
        batch = self.scincl_tokenizer(texts, padding=True, truncation=True,
            max_length=int(self.scincl.config.max_position_embeddings), return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        hidden = self.scincl(**batch).last_hidden_state
        special = torch.tensor([self.scincl_tokenizer.get_special_tokens_mask(row,
            already_has_special_tokens=True) for row in batch["input_ids"].cpu().tolist()], device=self.device)
        mask = batch["attention_mask"].bool() & ~special.bool()
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(pooled.float(), dim=-1)

    def _retrieve(self, summary: str) -> list[str]:
        queries = sentences(summary)
        vector = self._embed(queries)
        scores = (vector @ self.claim_vectors.T).max(0).values.float().cpu().numpy()
        dense = rank_from_scores(self.claim_ids, scores, self.pool_size)
        rankings = (dense, self.bm25.rank(queries, self.pool_size),
                    self.tfidf.rank(queries, self.pool_size))
        fusion: Counter[str] = Counter()
        for ranking in rankings:
            for rank, claim_id in enumerate(ranking, 1):
                fusion[claim_id] += 1.0 / (60 + rank)
        scored = fusion.most_common()
        threshold = scored[0][1] * self.relative_score
        qualifying = sum(score >= threshold for _, score in scored[:self.top_k])
        selected_k = min(len(scored), self.top_k, max(self.min_k, qualifying))
        return [claim_id for claim_id, _ in scored[:selected_k]]

    def _encode_windows(self, summary: str, claim_id: str):
        claim = self.claims[claim_id]
        claim_length = len(self.tokenizer(claim, add_special_tokens=False)["input_ids"])
        budget = self.max_length - claim_length - self.tokenizer.num_special_tokens_to_add(pair=True)
        if budget < 2:
            raise ValueError(f"Claim {claim_id} leaves insufficient summary context")
        stride = min(self.window_overlap, budget - 1)
        return self.tokenizer(
            claim, summary, padding="max_length", truncation="only_second",
            max_length=self.max_length, stride=stride, return_overflowing_tokens=True,
            return_offsets_mapping=True, return_tensors="pt")

    @staticmethod
    def _merge_spans(spans: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
        merged: list[list[int]] = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
            else: merged.append([start, end])
        return tuple((start, end) for start, end in merged)

    @torch.inference_mode()
    def score_detailed(self, summaries: list[str]) -> list[RewardResult]:
        results = []
        for summary in summaries:
            claim_probabilities: list[float] = []
            summary_spans: list[tuple[int, int]] = []
            for claim_id in self._retrieve(summary):
                encoded = self._encode_windows(summary, claim_id)
                offsets = encoded.pop("offset_mapping")
                window_probabilities: list[float] = []
                accepted_spans: list[tuple[int, int]] = []
                for start in range(0, len(encoded["input_ids"]), self.batch_size):
                    end = min(start + self.batch_size, len(encoded["input_ids"]))
                    inputs = {key: encoded[key][start:end].to(self.device)
                              for key in ("input_ids", "attention_mask", "token_type_ids")
                              if key in encoded}
                    output = self.model(**inputs)
                    probabilities = output["use_logits"].softmax(-1).float().cpu().tolist()
                    logits = output["span_logits"].float().cpu().numpy()
                    for local, probability in enumerate(probabilities):
                        index = start + local
                        window_probabilities.append(float(probability[1]))
                        if not self._is_used(probability): continue
                        mask = np.asarray([sequence == 1 and int(right) > int(left)
                                           for sequence, (left, right) in zip(
                                               encoded.sequence_ids(index), offsets[index].tolist())])
                        labels = constrained_viterbi(logits[local][mask]) if mask.any() else []
                        accepted_spans.extend(decode_spans(
                            summary, offsets[index].numpy()[mask], labels))
                maximum = max(window_probabilities)
                claim_probabilities.append(maximum)
                if self._is_used([1.0 - maximum, maximum]):
                    summary_spans.extend(accepted_spans)
            score = float(1.0 - max(claim_probabilities, default=0.0))
            results.append(RewardResult(score, self._merge_spans(summary_spans)))
        return results

    def score(self, summaries: list[str]) -> list[float]:
        return [item.score for item in self.score_detailed(summaries)]

    def __call__(self, completions: list[Any], **_: Any) -> list[RewardResult]:
        return self.score_detailed([completion_text(item) for item in completions])
