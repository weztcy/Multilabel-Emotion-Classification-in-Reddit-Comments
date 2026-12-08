"""Feature extraction, Reddit-aware tokenization, and target multi-hot encoding."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

# Regex capturing:
# 1. Words with internal apostrophes/hyphens (preserves don't, can't, isn't, single-letter 'i', 'u')
# 2. Common text emoticons (<3, :), :-), :(, :-(, :D, :P, ;), XD)
# 3. Repeated or single expressive punctuation (!, !!, ?, ??, ...)
# 4. Individual Unicode emojis / symbols / pictographs
_TOKEN_RE = re.compile(
    r"\[[a-z_]+\]"
    r"|(?:<3|[:;][-']?[)DdpP(/\\]|xD|XD)"
    r"|[a-z0-9]+(?:['’][a-z0-9]+)*"
    r"|!+|\?+|\.{2,}"
    r"|[\U0001F1E0-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B50\u2764\uFE0F]",
    flags=re.UNICODE,
)

SAMPLE_INFORMAL_COMMENTS = [
    "I'm so excited!! 😊 But don't know if it's gonna work... wtf??",
    "Can't believe you didn't tell me :( <3",
    "Wait, really?! Not sure why [NAME] said that lol 😂",
]


def reddit_tokenize(text: str) -> list[str]:
    """Tokenize informal Reddit text while preserving negations, punctuation, and emojis."""
    normalized = unicodedata.normalize("NFKC", text)
    # Normalize curly apostrophes and lowercase ASCII/Unicode consistently
    normalized = normalized.replace("’", "'").casefold()
    return _TOKEN_RE.findall(normalized)


def verify_informal_tokenization() -> list[dict[str, Any]]:
    """Verify tokenization output on representative informal comments."""
    results = []
    for comment in SAMPLE_INFORMAL_COMMENTS:
        results.append(
            {
                "text": comment,
                "tokens": reddit_tokenize(comment),
            }
        )
    return results


def encode_multihot(label_lists: list[list[int]], num_labels: int) -> np.ndarray:
    """Convert list of label-index lists into a binary multi-hot matrix (N, num_labels)."""
    y = np.zeros((len(label_lists), num_labels), dtype=np.int32)
    for row_idx, lbls in enumerate(label_lists):
        for l in lbls:
            if 0 <= l < num_labels:
                y[row_idx, l] = 1
    return y


def build_vectorizer(
    feature_set: str = "word_1_2",
    min_df: int = 2,
    max_features_word: int = 60000,
    max_features_char: int = 40000,
) -> TfidfVectorizer | FeatureUnion:
    """Build TF-IDF vectorizer for word (1, 2) or word (1, 2) + char_wb (3, 5)."""
    word_vec = TfidfVectorizer(
        tokenizer=reddit_tokenize,
        token_pattern=None,
        lowercase=False,  # handled inside reddit_tokenize
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features_word,
        sublinear_tf=True,
    )
    if feature_set == "word_1_2":
        return word_vec
    if feature_set == "word_1_2_char_3_5":
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=max(3, min_df),
            max_features=max_features_char,
            sublinear_tf=True,
        )
        return FeatureUnion(
            transformer_list=[
                ("word", word_vec),
                ("char", char_vec),
            ]
        )
    raise ValueError(f"feature_set tidak dikenal: {feature_set}")
