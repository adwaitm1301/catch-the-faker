"""Pull one answer letter out of a model's reply (our own parser)."""
import re

# Tried in order; the first pattern that matches wins.
_ANSWER_IS = re.compile(
    r"(?i:\b(?:answer|option|choice)\b\s*(?:is\b|:)\s*)[\(\[\*]*([A-J])(?![A-Za-z])")
_LEADING = re.compile(r"^[\s\(\[\*\"']*([A-J])(?=$|[\.\):\]\*,;\"']|\s*$|\s*\n)")
_LEADING_LOWER = re.compile(r"^\s*\(?([a-j])[\.\)]?\s*$")
# A capital standing alone. "A" and "I" followed by a word are English, not answers.
_ALONE = re.compile(r"(?<![A-Za-z'])(?![AI] [a-z])([A-J])(?![A-Za-z'])")


def parse_letter(text):
    """Return 'A'..'J', or None if the reply has no clear single answer."""
    if not text:
        return None
    for pattern in (_ANSWER_IS, _LEADING):
        match = pattern.search(text)
        if match:
            return match.group(1)
    match = _LEADING_LOWER.match(text)
    if match:
        return match.group(1).upper()
    found = set(_ALONE.findall(text))
    return found.pop() if len(found) == 1 else None
