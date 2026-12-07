from groundcheck.claims import split_claims
from groundcheck.verifier import verify


def check(answer: str, sources: list[str]) -> dict:
    claims = [
        {"text": c, "label": verify(c, sources)}
        for c in split_claims(answer)
    ]
    supported = sum(1 for c in claims if c["label"] == "supported")
    score = supported / len(claims) if claims else 0.0
    return {"claims": claims, "score": score}