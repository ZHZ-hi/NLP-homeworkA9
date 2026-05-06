from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import streamlit as st


MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
API_FALLBACK_MODEL = "yiyanghkust/finbert-tone-chinese"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_CACHE_DIR = PROJECT_ROOT / "hf_cache"
HF_API_MODELS = [MODEL_NAME, API_FALLBACK_MODEL]

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

_LOCAL_MODEL_DISABLED = False
_HF_API_DISABLED = False

LABEL_MAP = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "pos": "Positive",
    "neg": "Negative",
    "neu": "Neutral",
    "5 stars": "Positive",
    "4 stars": "Positive",
    "3 stars": "Neutral",
    "2 stars": "Negative",
    "1 star": "Negative",
    "label_0": "Neutral",
    "label_1": "Positive",
    "label_2": "Negative",
}

POSITIVE_KEYWORDS = [
    "好",
    "优秀",
    "满意",
    "喜欢",
    "推荐",
    "值得",
    "流畅",
    "清晰",
    "漂亮",
    "惊喜",
    "舒服",
    "棒",
    "强",
    "快",
    "香",
    "稳定",
    "划算",
]

NEGATIVE_KEYWORDS = [
    "差",
    "垃圾",
    "失望",
    "退货",
    "卡",
    "慢",
    "坏",
    "烫",
    "发热",
    "耗电",
    "没电",
    "看不清",
    "不清",
    "不行",
    "不好",
    "根本",
    "问题",
    "异响",
    "裂",
    "贵",
]


@dataclass(frozen=True)
class SentimentResult:
    label: str
    score: float
    source: str
    raw: Any


@st.cache_resource(show_spinner=False)
def load_sentiment_pipeline():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=str(HF_CACHE_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, cache_dir=str(HF_CACHE_DIR))
    return pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        framework="pt",
    )


def normalize_label(label: str) -> str:
    clean_label = str(label).strip().lower()
    return LABEL_MAP.get(clean_label, LABEL_MAP.get(clean_label.replace("_", " "), "Neutral"))


def analyze_sentiment(text: str) -> SentimentResult:
    global _HF_API_DISABLED, _LOCAL_MODEL_DISABLED

    clean_text = text.strip()
    if not clean_text:
        return SentimentResult(label="Neutral", score=0.0, source="empty", raw={})

    local_error = None
    if not _LOCAL_MODEL_DISABLED:
        try:
            classifier = load_sentiment_pipeline()
            output = classifier(clean_text[:512], truncation=True)[0]
            return SentimentResult(
                label=normalize_label(output.get("label", "neutral")),
                score=float(output.get("score", 0.0)),
                source="huggingface",
                raw=output,
            )
        except Exception as exc:
            local_error = str(exc)
            if "PermissionError" in local_error or ".incomplete" in local_error or ".lock" in local_error:
                _LOCAL_MODEL_DISABLED = True

    api_error = None
    if not _HF_API_DISABLED:
        try:
            output = analyze_with_hf_api(clean_text)
            output["local_pipeline_error"] = local_error
            return SentimentResult(
                label=normalize_label(output.get("label", "neutral")),
                score=float(output.get("score", 0.0)),
                source="huggingface_api",
                raw=output,
            )
        except Exception as exc:
            api_error = str(exc)
            _HF_API_DISABLED = True

    fallback = rule_based_sentiment(clean_text)
    return SentimentResult(
        label=fallback.label,
        score=fallback.score,
        source="rule_fallback",
        raw={"local_pipeline_error": local_error, "api_error": api_error, "fallback": fallback.raw},
    )


def analyze_with_hf_api(text: str) -> dict[str, Any]:
    headers = {}
    token = get_hf_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    errors = []
    for model_name in HF_API_MODELS:
        try:
            response = requests.post(
                f"https://api-inference.huggingface.co/models/{model_name}",
                headers=headers,
                json={"inputs": text[:512], "options": {"wait_for_model": True}},
                timeout=8,
            )
            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(payload["error"])

            candidates = payload[0] if payload and isinstance(payload[0], list) else payload
            if not candidates:
                raise RuntimeError("Hugging Face API returned an empty response")

            best = max(candidates, key=lambda item: float(item.get("score", 0.0)))
            best["model"] = model_name
            return best
        except Exception as exc:
            errors.append(f"{model_name}: {exc}")

    raise RuntimeError(" | ".join(errors))


def get_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if token:
        return token

    try:
        return st.secrets.get("HF_TOKEN")
    except Exception:
        return None


def rule_based_sentiment(text: str) -> SentimentResult:
    positive_hits = sum(1 for word in POSITIVE_KEYWORDS if word in text)
    negative_hits = sum(1 for word in NEGATIVE_KEYWORDS if word in text)

    if positive_hits == negative_hits:
        label = "Neutral"
        score = 0.58 if positive_hits else 0.5
    elif positive_hits > negative_hits:
        label = "Positive"
        score = min(0.95, 0.68 + 0.08 * (positive_hits - negative_hits))
    else:
        label = "Negative"
        score = min(0.95, 0.68 + 0.08 * (negative_hits - positive_hits))

    return SentimentResult(
        label=label,
        score=score,
        source="rule",
        raw={"positive_hits": positive_hits, "negative_hits": negative_hits},
    )


def batch_analyze(texts: list[str]) -> list[SentimentResult]:
    return [analyze_sentiment(text) for text in texts]
