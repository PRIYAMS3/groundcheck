from groundcheck.claims import split_claims


def test_drops_refusal():
    assert split_claims("Unable to answer based on given passages.") == []


def test_keeps_numbered_claims_across_newlines():
    assert split_claims("1. Duration: A is long.\n2. Formation: B is short.") == [
        "Duration: A is long.",
        "Formation: B is short.",
    ]


def test_splits_normal_two_sentence_answer():
    assert split_claims("The sky is blue today. Water freezes at zero degrees.") == [
        "The sky is blue today.",
        "Water freezes at zero degrees.",
    ]
