import asyncio

from intent_cli import classify, fake_llm, run_all, strip_fences


def make_llm(answers):
    it = iter(answers)

    async def llm(text):
        return next(it)

    return llm


def test_strip_fences():
    raw = '```json\n{"intent": "book"}\n```'
    assert strip_fences(raw) == '{"intent": "book"}'


def test_fake_llm_cancel():
    raw = asyncio.run(fake_llm("Mera appointment cancel kar do"))
    assert raw == '{"intent": "cancel"}'


def test_classify_good_answer():
    llm = make_llm(['{"intent": "book"}'])
    result = asyncio.run(classify("Kal appointment chahiye", llm))
    assert result["intent"] == "book"
    assert result["ok"] is True
    assert result["tries"] == 1


def test_classify_retry_then_success():
    llm = make_llm(["Sure! book", '{"intent": "cancel"}'])
    result = asyncio.run(classify("Appointment cancel kar do", llm))
    assert result["intent"] == "cancel"
    assert result["ok"] is True
    assert result["tries"] == 2


def test_classify_fallback_after_max_tries():
    llm = make_llm(["???", "???", "???"])
    result = asyncio.run(classify("kuch bhi", llm, max_tries=3))
    assert result["intent"] == "other"
    assert result["ok"] is False
    assert result["tries"] == 3


def test_run_all_counts_fallbacks():
    llm = make_llm(['{"intent": "book"}', "???", "???", "???"])
    output = asyncio.run(run_all(["a", "b"], llm, max_tries=3))
    assert output["fallback_count"] == 1