"""Linguistic preprocessing and project registry for the Dalpiaz RE24 entity baseline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import spacy
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from spacy.language import Language

DEFAULT_DALPIAZ_ROOT = Path("data/raw/Material-RE24-main/A Benchmark for Domain Model")

PROJECT_SPECS: dict[str, dict[str, str]] = {
    "Camperplus": {"txt": "camperplus.txt", "excel_col": "Camperplus"},
    "Fish&Chips": {"txt": "Fish_Chips.txt", "excel_col": "Fish&Chips"},
    "Grocery": {"txt": "grocery.txt", "excel_col": "Grocery"},
    "Planningpoker": {"txt": "planningpoker.txt", "excel_col": "Planningpoker"},
    "Recycling": {"txt": "recycling.txt", "excel_col": "Recycling"},
    "School": {"txt": "school.txt", "excel_col": "School"},
    "Sports": {"txt": "sports.txt", "excel_col": "Sports"},
    "Supermarket": {"txt": "supermarket.txt", "excel_col": "Supermarket"},
    "Ticket": {"txt": "Ticket.txt", "excel_col": "Ticket"},
}

_STEMMER = PorterStemmer()
_CONNEXTRA_RE = re.compile(
    r"^\s*As\s+(?:an?\s+)?(?P<user_role>.+?),\s*I\s+want\s+(?P<action>.+?)(?:,\s*so\s+that\s+(?P<benefit>.+))?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConnextraSegments:
    """Character-offset spans for the three Connextra user-story segments."""

    user_role: tuple[int, int] | None
    action: tuple[int, int] | None
    benefit: tuple[int, int] | None


def load_spacy_model(model_name: str = "en_core_web_sm") -> Language:
    """Load the configured spaCy pipeline."""
    return spacy.load(model_name)


def get_stopwords() -> set[str]:
    """Return English stopwords plus basic punctuation matching the original notebook."""
    sw = set(stopwords.words("english"))
    sw.update({",", "."})
    return sw


def normalize_phrase(text: str) -> str:
    """Normalize a candidate or label phrase without destructive stemming."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def stem_token(token: str) -> str:
    """Porter-stem a single token, preserving the original 'estimator' special case."""
    lower = token.lower().strip()
    if lower in {"estimator", "estimators"}:
        return "estimator"
    return _STEMMER.stem(lower)


def stem_phrase(text: str) -> str:
    """Porter-stem each normalized token in a phrase for fallback label matching."""
    norm = normalize_phrase(text)
    if not norm:
        return ""
    return " ".join(stem_token(tok) for tok in norm.split())


def read_user_stories(file_path: Path) -> list[tuple[int, str]]:
    """Read non-empty user stories from a .txt file with (story_index, line) pairs."""
    try:
        raw = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = file_path.read_text(encoding="cp1252")
    stories: list[tuple[int, str]] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped:
            stories.append((len(stories), stripped))
    return stories


def split_connextra_segments(line: str) -> ConnextraSegments:
    """Locate character spans for User Role, Action, and Benefit in a user story."""
    match = _CONNEXTRA_RE.match(line)
    if not match:
        return ConnextraSegments(user_role=None, action=None, benefit=None)
    return ConnextraSegments(
        user_role=match.span("user_role") if match.group("user_role") else None,
        action=match.span("action") if match.group("action") else None,
        benefit=match.span("benefit") if match.group("benefit") else None,
    )


def segment_for_span(
    start_char: int, end_char: int, segments: ConnextraSegments
) -> str:
    """Return which Connextra segment ('user_role', 'action', 'benefit', or 'other') covers a span."""
    for name in ("user_role", "action", "benefit"):
        bounds = getattr(segments, name)
        if bounds is not None and start_char >= bounds[0] and end_char <= bounds[1]:
            return name
    return "other"
