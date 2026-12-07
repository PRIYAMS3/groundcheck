import re


NON_CLAIM_PHRASES = (
    "unable to answer",
    "cannot answer",
    "can't answer",
    "the passage does not",
    "the passages do not",
    "without further information",
    "not enough information",
)

_LIST_MARKER = re.compile(r"\s*\d+[.)]\s*")
_LEADING_MARKERS = re.compile(r"^(?:(?:[-*•‣▪]+\s*)|(?:\(?\d+\)?[.)]\s*))*")


def split_claims(answer: str, drop_non_claims: bool = True) -> list[str]:
    parts = re.split(r"(?<!\d)(?<=[.!?])\s+|\r?\n+", answer.strip())
    merged_parts = []
    pending_marker = ""

    for part in parts:
        part = part.strip()
        if not part:
            continue
        if _LIST_MARKER.fullmatch(part):
            pending_marker = part
            continue
        if pending_marker:
            part = f"{pending_marker} {part}"
            pending_marker = ""
        merged_parts.append(part)

    claims = []
    for part in merged_parts:
        claim = _LEADING_MARKERS.sub("", part).strip()
        if not claim:
            continue
        if drop_non_claims:
            lowered = claim.casefold()
            if any(phrase in lowered for phrase in NON_CLAIM_PHRASES):
                continue
            if lowered.startswith(
                ("based on the provided passages", "based on the given passages")
            ) and claim.endswith(":"):
                continue
            if claim.endswith("?") or len(claim.split()) < 3:
                continue
        claims.append(claim)

    return claims