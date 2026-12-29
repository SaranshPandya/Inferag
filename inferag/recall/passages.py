"""Splits sources into passages and compares versions. No database or network."""
import hashlib
import re
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

HEADING = re.compile(r"#{1,6}\s+(.*?)\s*#*\s*$")
MIN_SIMILARITY = 0.6
# Pairing compares every old passage with every new one, so skip it on huge rewrites.
# They are then reported as removed and added, and decisions are still found.
MAX_COMPARISONS = 40_000


def text_hash(text: str) -> str:
    """Hash text, ignoring how it is wrapped."""
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def split_passages(text: str) -> List[Dict[str, str]]:
    """Split at blank lines and Markdown headings, without overlap."""
    passages: List[Dict[str, str]] = []
    heading = ""
    lines: List[str] = []

    def finish():
        if lines:
            content = "\n".join(lines)
            passages.append({
                "heading": heading,
                "content": content,
                # The heading is part of the meaning: "30 days" under Refunds is
                # not the same rule as "30 days" under Exchanges.
                "content_hash": text_hash(f"{heading}\n{content}"),
            })
            lines.clear()

    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            finish()
            heading = match[1]
        elif line.strip():
            lines.append(line.strip())
        else:
            finish()
    finish()
    return passages


def compare(old: List[Dict[str, Any]],
            new: List[Dict[str, Any]]) -> List[Tuple[Optional[int], Optional[int]]]:
    """Return changed passages as (old id, new id); None means added or removed."""
    unmatched = defaultdict(list)
    for passage in new:
        unmatched[passage["content_hash"]].append(passage)
    removed = []
    for passage in old:
        same = unmatched[passage["content_hash"]]
        if same:
            same.pop(0)
        else:
            removed.append(passage)
    left = {p["id"] for passages in unmatched.values() for p in passages}
    added = [p for p in new if p["id"] in left]

    candidates = []
    if len(removed) * len(added) <= MAX_COMPARISONS:
        for before in removed:
            for after in added:
                matcher = SequenceMatcher(None, before["content"], after["content"], False)
                if (matcher.real_quick_ratio() >= MIN_SIMILARITY
                        and matcher.quick_ratio() >= MIN_SIMILARITY
                        and matcher.ratio() >= MIN_SIMILARITY):
                    same_heading = before["heading"] == after["heading"]
                    candidates.append(
                        (same_heading, matcher.ratio(), before["id"], after["id"])
                    )
    pairs: Dict[int, int] = {}
    for _, _, before_id, after_id in sorted(candidates, key=lambda c: c[:2], reverse=True):
        if before_id not in pairs and after_id in left:
            pairs[before_id] = after_id
            left.remove(after_id)
    return ([(p["id"], pairs.get(p["id"])) for p in removed]
            + [(None, p["id"]) for p in added if p["id"] in left])
