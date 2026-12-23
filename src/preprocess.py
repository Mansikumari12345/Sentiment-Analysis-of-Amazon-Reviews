"""Text cleaning used by both training and prediction.

The same function is applied at train time and at predict time, so the model
always sees text in the form it was trained on.
"""

import html
import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_KEEP_RE = re.compile(r"[^a-z0-9\s]")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip markup, punctuation and extra spaces.

    Stopwords are deliberately kept: negations such as "not" and "never"
    carry most of the sentiment signal, and TF-IDF already down-weights the
    very frequent words.
    """
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)          # &amp; -> &, &quot; -> "
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)  # Amazon reviews contain <br />
    cleaned = cleaned.lower()
    cleaned = _URL_RE.sub(" urltoken ", cleaned)
    cleaned = _EMAIL_RE.sub(" emailtoken ", cleaned)
    cleaned = unicodedata.normalize("NFKD", cleaned)  # cafe -> cafe
    cleaned = _KEEP_RE.sub(" ", cleaned)   # drops punctuation and accents
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        # Non-Latin text (e.g. Hindi) is stripped by the ASCII filter above.
        # Fall back to the original so the model still gets some signal.
        cleaned = _SPACE_RE.sub(" ", str(text).lower()).strip()
    return cleaned
