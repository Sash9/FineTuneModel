from generate.acceptance import run


def test_phase3_acceptance():
    failures = [(name, detail) for name, ok, detail in run() if not ok]
    assert failures == []
