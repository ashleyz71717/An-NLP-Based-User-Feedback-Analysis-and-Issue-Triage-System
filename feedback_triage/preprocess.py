"""Lightweight English normalization for retrieval (keeps numbers and negation)."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Negation terms are intentionally NOT stopwords: "not working" != "working".
STOPWORDS = set("""
a an the and or but if then than that this these those of to in on at for with by from
as is are was were be been being it its he she they them his her their you your we our
i me my us am do does did doing done have has had having will would could should may might
must can so very too just also only own same s t re ve ll m d o about into over under more
most some any all each few other such no not never cannot cant dont doesnt wont isnt
wasnt arent didnt doesnt havent hasnt hadnt wouldnt couldnt shouldnt please thanks thank
""".split())

NEGATION = {"not", "no", "never", "cannot", "cant", "dont", "doesnt", "wont", "isnt", "wasnt", "arent", "didnt"}

# Domain plurals kept explicit to avoid mangling short tokens like "plus".
IRREGULAR_PLURALS = {
    "pdfs": "pdf", "files": "file", "images": "image", "photos": "photo",
    "apps": "app", "videos": "video", "messages": "message", "chats": "chat",
    "answers": "answer", "questions": "question", "errors": "error",
    "crashes": "crash", "links": "link", "docs": "doc", "voices": "voice",
}


def normalize_text(text: str) -> str:
    return (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("'", "").lower().strip())


def content_key(text: str) -> str:
    return " ".join(normalize_text(text).split())


def light_stem(word: str) -> str:
    """Very conservative suffix stripping (no external NLP model required)."""
    if word in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[word]
    if len(word) <= 4 or word in NEGATION:
        return word
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith("ss"):
                return word
            return "y" if suffix == "ies" else word[: -len(suffix)]
    return word


def tokenize(text: str, stem: bool = True) -> list[str]:
    tokens = TOKEN_RE.findall(normalize_text(text))
    return [
        (light_stem(t) if stem and t not in NEGATION else t)
        for t in tokens
        if len(t) >= 2 and (t in NEGATION or t not in STOPWORDS)
    ]
