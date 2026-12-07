import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()
    return _tokenizer, _model


def verify(claim: str, sources: list[str]) -> str:
    tokenizer, model = _load()
    labels = set()

    for source in sources:
        inputs = tokenizer(source, claim, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**inputs).logits
        pred = model.config.id2label[int(logits.argmax(dim=-1))].lower()
        labels.add(pred)

    if "entailment" in labels:
        return "supported"
    if "contradiction" in labels:
        return "contradicted"
    return "unsupported"