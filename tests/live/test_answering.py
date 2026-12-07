from __future__ import annotations

from datetime import date

import pytest

from conftest import DRAFT_OK, VERIFIED, FakeKB, FakeTextModel, chunk
from voice_agent.config import Settings
from voice_agent.live import GeminiTextModel, GroundedAnswerer
from voice_agent.live.answering import (
    DEFAULT_TEXT_MODEL,
    unsupported_numbers,
    verifier_from_settings,
)

TODAY = date(2026, 12, 6)


async def ask(kb: FakeKB, model: FakeTextModel, as_of: date | None = None):
    return await GroundedAnswerer(kb, model, today=lambda: TODAY).answer(
        "What is the return window?", language="hi", session_id="s1", as_of=as_of
    )


async def test_verified_answer_carries_deduplicated_sources():
    kb = FakeKB([chunk("returns-policy"), chunk("returns-policy"), chunk("warranty")])
    model = FakeTextModel({**DRAFT_OK, "used_passage_ids": ["P1", "P2", "P9"]}, VERIFIED)

    result = await ask(kb, model)

    assert result.answered is True
    assert result.answer == "Returns are accepted within 30 days."
    assert [s.entry_id for s in result.sources] == ["returns-policy"]
    assert result.sources[0].version == "1.2.0"
    assert result.sources[0].path == "knowledge/entries/policy/returns-policy.md"
    assert kb.gaps == []
    assert kb.whole_entries is True  # the reader gets full entries, not single sections
    assert len(model.prompts) == 2
    # The verifier sees only the passages the draft cited.
    assert "[P1]" in model.prompts[1] and "[P3]" not in model.prompts[1]


async def test_no_retrieval_logs_gap_without_calling_the_model():
    kb = FakeKB([])
    model = FakeTextModel()

    result = await ask(kb, model)

    assert result.answered is False and result.reason
    assert kb.gaps == [("What is the return window?", "hi", "s1")]
    assert model.prompts == []


async def test_low_scoring_passages_count_as_no_retrieval():
    kb = FakeKB([chunk(score=0.05)])
    result = await ask(kb, FakeTextModel())
    assert result.answered is False
    assert len(kb.gaps) == 1


async def test_draft_not_answerable_logs_gap(kb: FakeKB):
    model = FakeTextModel({"answerable": False, "answer": "", "used_passage_ids": []})
    result = await ask(kb, model)
    assert result.answered is False
    assert len(kb.gaps) == 1
    assert len(model.prompts) == 1


async def test_draft_without_valid_citation_is_rejected(kb: FakeKB):
    model = FakeTextModel({**DRAFT_OK, "used_passage_ids": ["P7"]})
    result = await ask(kb, model)
    assert result.answered is False
    assert len(kb.gaps) == 1


async def test_verifier_rejection_logs_gap(kb: FakeKB):
    model = FakeTextModel(DRAFT_OK, {"supported": False, "unsupported_claims": ["30 days"]})

    result = await ask(kb, model)

    assert result.answered is False
    assert result.answer == "" and result.sources == []
    assert "verification" in result.reason
    assert len(kb.gaps) == 1


async def test_text_model_failure_is_an_honest_unknown(kb: FakeKB):
    result = await ask(kb, FakeTextModel(RuntimeError("boom")))
    assert result.answered is False and result.failed is True
    # Nothing was checked, so nothing is reported to the content team as missing.
    assert kb.gaps == []


async def test_searches_for_today_unless_another_day_is_asked_for(kb: FakeKB):
    await ask(kb, FakeTextModel(DRAFT_OK, VERIFIED))
    await ask(kb, FakeTextModel(DRAFT_OK, VERIFIED), as_of=date(2027, 2, 1))

    assert kb.searched_days == [TODAY, date(2027, 2, 1)]


async def test_sources_and_passages_carry_the_effective_window():
    kb = FakeKB([chunk("price-q4", effective_from="2026-10-01", effective_to="2027-06-30")])
    model = FakeTextModel(DRAFT_OK, VERIFIED)

    result = await ask(kb, model)

    source = result.sources[0]
    assert (source.effective_from, source.effective_to) == ("2026-10-01", "2027-06-30")
    # The drafter is told the day it answers for and how long the passage applies. The
    # end is more than the notice period away, so nothing else is looked up.
    assert "must be right on 6 December 2026" in model.prompts[0]
    assert "in force until 30 June 2027)" in model.prompts[0]
    assert kb.searched_days == [TODAY]


async def test_an_entry_ending_soon_is_answered_with_what_replaces_it():
    current = chunk("price-q4", text="Price: 38000.", effective_to="2026-12-31")
    care = chunk("care-notes")
    kb = FakeKB([current, care])
    successor = chunk("price-q1", text="Price: 41500.", effective_from="2027-01-01")
    kb.on_day["2027-01-01"] = [successor, care]
    answer = "It is 38000 now and 41500 from 1 January 2027."
    model = FakeTextModel(
        {"answerable": True, "answer": answer, "used_passage_ids": ["P1", "P3"]}, VERIFIED
    )

    result = await ask(kb, model)

    # Searched again for the day after the current price ends.
    assert kb.searched_days == [TODAY, date(2027, 1, 1)]
    draft, verify = model.prompts
    # The successor is added once, marked as not yet applying; the entry in force on both
    # days is not repeated.
    assert "[P3] Price Q1" in draft and "[P4]" not in draft
    assert "NOT IN FORCE on 6 December 2026: applies only from 1 January 2027" in draft
    assert "in force until 31 December 2026" in draft
    # The verifier sees the same marking, so the change date is checked like any fact.
    assert "applies only from 1 January 2027" in verify
    assert result.answered is True and result.answer == answer
    assert [(s.entry_id, s.effective_from, s.effective_to) for s in result.sources] == [
        ("price-q4", None, "2026-12-31"),
        ("price-q1", "2027-01-01", None),
    ]


async def test_an_answer_built_only_on_a_future_entry_is_refused():
    kb = FakeKB([chunk("price-q4", effective_to="2026-12-31")])
    kb.on_day["2027-01-01"] = [chunk("price-q1", effective_from="2027-01-01")]
    model = FakeTextModel({**DRAFT_OK, "used_passage_ids": ["P2"]}, VERIFIED)

    result = await ask(kb, model)

    assert result.answered is False and "not yet in force" in result.reason
    assert len(model.prompts) == 1  # refused before the verifier is asked
    assert len(kb.gaps) == 1


async def test_a_question_about_a_later_day_is_answered_from_that_days_entries():
    kb = FakeKB([chunk("price-q4", effective_to="2026-12-31")])
    kb.on_day["2027-01-15"] = [chunk("price-q1", effective_from="2027-01-01")]
    model = FakeTextModel(DRAFT_OK, VERIFIED)

    result = await ask(kb, model, as_of=date(2027, 1, 15))

    # On that day the entry is in force: it is the answer, not a notice of a change.
    assert result.answered is True
    assert [s.entry_id for s in result.sources] == ["price-q1"]
    assert "NOT IN FORCE" not in model.prompts[0].split("Passages:")[1]
    assert "must be right on 15 January 2027" in model.prompts[0]


async def test_a_failed_look_ahead_does_not_cost_the_answer():
    class FailsOnLaterDays(FakeKB):
        def search(self, query, *, as_of=None, **kwargs):
            if as_of != TODAY:
                raise RuntimeError("embedding service is down")
            return super().search(query, as_of=as_of, **kwargs)

    kb = FailsOnLaterDays([chunk("price-q4", effective_to="2026-12-31")])

    result = await ask(kb, FakeTextModel(DRAFT_OK, VERIFIED))

    assert result.answered is True
    assert kb.gaps == []


async def test_repository_price_question_gets_next_quarters_price_as_a_notice(tmp_path):
    """End to end over the real entries (offline embedder): Q4 answers, Q1 is the notice."""
    from pathlib import Path

    from voice_agent.kb import HashingEmbedder, LocalKnowledgeBase

    knowledge = Path(__file__).resolve().parents[2] / "knowledge"
    kb = LocalKnowledgeBase(knowledge, tmp_path, HashingEmbedder())
    kb.rebuild_index()
    model = FakeTextModel(DRAFT_OK, VERIFIED)
    # Lexical scores are lower than Gemini's, hence the lower bar.
    answerer = GroundedAnswerer(kb, model, min_score=0.2, today=lambda: TODAY)

    await answerer.answer("Cardiora Pulse-3 list price", language="en", session_id="s1")

    headers = [line for line in model.prompts[0].splitlines() if line.startswith("[P")]
    assert headers[0].startswith("[P1] Cardiora Pulse-3 list price 2026 Q4")
    assert headers[0].endswith("in force until 31 December 2026)")
    upcoming = [line for line in headers if "Cardiora Pulse-3 list price 2027 Q1" in line]
    assert len(upcoming) == 1
    assert upcoming[0].endswith(
        "NOT IN FORCE on 6 December 2026: applies only from 1 January 2027)"
    )


# -- cheaper verifier ---------------------------------------------------------------


async def ask_with(kb: FakeKB, drafter: FakeTextModel, **options):
    return await GroundedAnswerer(kb, drafter, **options).answer(
        "What is the return window?", language="hi", session_id="s1"
    )


async def test_separate_verifier_model_checks_the_draft(kb: FakeKB):
    drafter, verifier = FakeTextModel(DRAFT_OK), FakeTextModel(VERIFIED)

    result = await ask_with(kb, drafter, verifier_model=verifier)

    assert result.answered is True
    assert len(drafter.prompts) == 1 and "ONLY the approved passages" in drafter.prompts[0]
    assert len(verifier.prompts) == 1 and "strict fact checker" in verifier.prompts[0]


async def test_separate_verifier_model_can_still_refuse(kb: FakeKB):
    verifier = FakeTextModel({"supported": False, "unsupported_claims": ["30 days"]})
    result = await ask_with(kb, FakeTextModel(DRAFT_OK), verifier_model=verifier)
    assert result.answered is False and result.answer == ""
    assert len(kb.gaps) == 1


async def test_failing_verifier_model_means_no_answer(kb: FakeKB):
    verifier = FakeTextModel(RuntimeError("model not found"))
    result = await ask_with(kb, FakeTextModel(DRAFT_OK), verifier_model=verifier)
    assert result.answered is False and result.failed is True
    assert kb.gaps == []


def test_unsupported_numbers_compares_figures_not_formatting():
    passages = {"P1": chunk(text="The fee is Rs 1,500 for 30 days. Tolerance is 0.5 mm.")}
    assert unsupported_numbers("It costs 1500 for 30 days, within 0.5 mm.", passages) == set()
    assert unsupported_numbers("It costs 1,500.", passages) == set()
    assert unsupported_numbers("It costs 2,500 for 45 days.", passages) == {"2500", "45"}
    assert unsupported_numbers("Tolerance is 5 mm.", passages) == {"5"}
    assert unsupported_numbers("No figures here.", passages) == set()


def test_number_guard_treats_the_same_value_in_another_form_as_supported():
    passages = {
        "P1": chunk(
            text="List price Rs 1,45,000. Carry two spare cables and twenty-four electrodes. "
            "A full charge takes 2.5 hours. The plan costs Rs 3 lakh. Firmware 1.2.0.",
            effective_from="2026-10-01",
            effective_to="2026-12-31",
            facts={"list_price_inr": 145000, "warranty_months": 12, "in_stock": True},
            fact_units={"list_price_inr": "INR"},
        )
    }
    day = date(2026, 12, 6)

    def refused(answer: str, question: str = "") -> set[str]:
        return unsupported_numbers(answer, passages, day, question)

    # Thousands separators, Western or Indian, and a scale word, are the same number.
    for price in ("145000", "145,000", "1,45,000", "Rs 145000.00", "1.45 lakh", "145 thousand"):
        assert refused(f"The list price is {price}.") == set(), price
    assert refused("The plan costs 300000, that is 3 lakh.") == set()
    # A number the passage writes as a word may be said in digits.
    assert refused("Carry 2 spare cables and 24 electrodes.") == set()
    # Trailing zeros and a version string change nothing.
    assert refused("A full charge takes 2.50 hours on firmware 1.2.0.") == set()
    # A value held only in the typed facts counts: here the text never says 12.
    assert refused("The warranty is 12 months.") == set()
    # The validity dates in the passage header, in words or as an ISO date, and the day
    # the answer is for.
    assert refused("Valid from 1 October 2026 until 31 December 2026.") == set()
    assert refused("Valid until 31/12/2026, that is 2026-12-31.") == set()
    assert refused("As of 6 December 2026 the price is 1,45,000.") == set()
    # A number the caller stated is not a claim of the answer.
    assert refused("For 3 devices it is 1,45,000 each.", "What do 3 devices cost?") == set()
    assert refused("For 3 devices it is 1,45,000 each.") == {"3"}


def test_number_guard_still_refuses_rounding_and_other_values():
    passages = {"P1": chunk(text="List price Rs 38,000. Tolerance 0.5 mm. Twenty units per box.")}

    def refused(answer: str) -> set[str]:
        return unsupported_numbers(answer, passages, date(2026, 12, 6))

    assert refused("It costs about 40 thousand.") == {"40000"}
    assert refused("It costs about 0.4 lakh.") == {"40000"}
    assert refused("It costs 38 lakh.") == {"3800000"}  # the right digits, the wrong scale
    assert refused("It costs 38.") == {"38"}  # part of a number is not the number
    assert refused("It costs 3,800.") == {"3800"}
    assert refused("Tolerance is 5 mm.") == {"5"}
    assert refused("There are 21 units per box.") == {"21"}
    assert refused("Valid until 31 March 2027.") == {"31", "2027"}


async def test_passages_show_typed_facts_on_their_own_line_and_the_draft_is_told_to_quote_them():
    priced = chunk(
        "price-q4",
        text="The list price is Rs 38,000.",
        effective_to="2027-06-30",
        facts={"list_price_inr": 38000, "in_stock": True, "fault_code": "E34"},
        fact_units={"list_price_inr": "INR"},
    )
    kb = FakeKB([priced, chunk("care-notes")])
    model = FakeTextModel({**DRAFT_OK, "used_passage_ids": ["P1"]}, VERIFIED)

    result = await ask(kb, model)

    draft, verify = model.prompts
    passage = (
        "[P1] Price Q4 (v1.2.0, source: document; in force until 30 June 2027)\n"
        "Facts: list_price_inr=38000 INR; in_stock=true; fault_code=E34\n"
        "The list price is Rs 38,000."
    )
    # The value is raw, with its unit; the drafter and the verifier see the same line.
    assert passage in draft and passage in verify
    assert "Take numbers from it as written" in draft and "say the unit" in draft
    # A passage without typed facts gets no such line.
    assert "[P2] Care Notes (v1.2.0, source: document)\nReturns are accepted" in draft
    # The facts go with the source for code in this process, but are in nothing that is
    # sent on: neither the Live model's tool result nor the browser's sources frame.
    assert result.sources[0].facts == priced.facts
    assert "facts" not in result.model_dump(mode="json")["sources"][0]
    assert "38000" not in result.model_dump_json()


async def test_number_check_lets_a_number_from_the_question_or_the_facts_through():
    kb = FakeKB([chunk(text="Each unit is covered.", facts={"warranty_months": 12})])
    answer = "Each of the 3 units is covered for 12 months."
    model = FakeTextModel({**DRAFT_OK, "answer": answer}, VERIFIED)

    result = await GroundedAnswerer(kb, model, number_check=True, today=lambda: TODAY).answer(
        "Are my 3 units covered?", language="en", session_id="s1"
    )

    assert result.answered is True and result.answer == answer
    assert len(model.prompts) == 2  # passed the guard, then the verifier


async def test_number_check_refuses_a_made_up_figure_without_the_verifier(kb: FakeKB):
    # The passage says 30 days. The draft says 45, and would have fooled this verifier.
    drafter = FakeTextModel({**DRAFT_OK, "answer": "Returns are accepted within 45 days."})
    verifier = FakeTextModel(VERIFIED)

    result = await ask_with(kb, drafter, verifier_model=verifier, number_check=True)

    assert result.answered is False and "verification" in result.reason
    assert verifier.prompts == []
    assert len(kb.gaps) == 1


async def test_number_check_never_replaces_the_verifier(kb: FakeKB):
    # The numbers match, so the draft goes on to the verifier, which still has the last word.
    rejecting = FakeTextModel(DRAFT_OK, {"supported": False, "unsupported_claims": ["x"]})
    assert (await ask_with(kb, rejecting, number_check=True)).answered is False
    assert len(rejecting.prompts) == 2

    passing = FakeTextModel(DRAFT_OK, VERIFIED)
    assert (await ask_with(kb, passing, number_check=True)).answered is True
    assert len(passing.prompts) == 2


def test_verifier_model_comes_from_the_settings():
    base = Settings(_env_file=None, gemini_api_key="k", google_genai_use_vertexai=False)
    assert verifier_from_settings(base) is None
    # On Vertex AI the lighter model checks drafts unless another one is named.
    vertex = base.model_copy(
        update={"google_genai_use_vertexai": True, "google_cloud_project": "p"}
    )
    assert verifier_from_settings(vertex)._model == "gemini-3.5-flash-lite"
    # Each of the two models falls back to the other, so one slow model ends no lookup.
    assert verifier_from_settings(vertex)._models_to_try() == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
    ]
    assert GeminiTextModel(vertex)._models_to_try() == [
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
    ]

    cheaper = verifier_from_settings(base.model_copy(update={"verifier_model": "x-flash-lite"}))
    assert isinstance(cheaper, GeminiTextModel)
    assert cheaper._model == "x-flash-lite"
    # The drafting model is untouched by the verifier setting.
    assert GeminiTextModel(base.model_copy(update={"verifier_model": "x"}))._model == (
        DEFAULT_TEXT_MODEL
    )


# -- the number guard against the real entries ----------------------------------------


def _real_passages() -> dict[str, object]:
    """Each approved repository entry as the whole-entry passage the drafter is given."""
    from pathlib import Path

    from voice_agent.kb import load_entries
    from voice_agent.kb.entries import approved

    entries, errors = load_entries(Path(__file__).resolve().parents[2] / "knowledge")
    assert errors == []
    return {
        entry.id: chunk(
            entry.id,
            text=f"# {entry.title}\n\n{entry.body}",
            effective_from=entry.effective_from,
            effective_to=entry.effective_to,
            facts=entry.facts,
            fact_units=entry.fact_units,
        )
        for entry in approved(entries)
    }


def _eval_cases() -> list[dict]:
    from pathlib import Path

    import yaml

    file = Path(__file__).resolve().parents[2] / "evals" / "questions.yaml"
    return [case for case in yaml.safe_load(file.read_text(encoding="utf-8")) if case["source"]]


def test_number_guard_does_not_refuse_the_expected_answer_to_any_eval_question():
    """Not a live evaluation: no model wrote these answers. For every answerable question
    in evals/questions.yaml, an answer that states the expected figures, in each form a
    correct answer could reasonably use, passes the guard against the real source entry."""
    import re

    passages = _real_passages()
    cases = _eval_cases()
    checked = 0
    for case in cases:
        for entry_id in case["source"]:
            source = {"P1": passages[entry_id]}
            for alternatives in case["expect"]:
                for fact in alternatives:
                    if not re.fullmatch(r"\d+(\.\d+)?", fact):
                        continue
                    forms = [fact]
                    if fact.isdigit() and len(fact) > 3:
                        whole = int(fact)
                        head, last3 = divmod(whole, 1000)
                        indian = f"{last3:03d}"
                        while head:  # 145000 is written 1,45,000 in India
                            head, pair = divmod(head, 100)
                            indian = f"{pair:02d},{indian}" if head else f"{pair},{indian}"
                        forms += [f"{whole:,}", indian, f"Rs {whole:,}.00"]
                    for form in forms:
                        answer = f"As of 6 December 2026 the answer is {form}."
                        missing = unsupported_numbers(answer, source, TODAY, case["q"])
                        # A question may accept a source that does not hold the figure in
                        # any form; then the eval would mark that answer wrong anyway.
                        if len(case["source"]) == 1:
                            assert missing == set(), (case["q"], entry_id, form)
                        checked += 1
    assert len(cases) >= 30 and checked >= 35, (len(cases), checked)


def test_number_guard_passes_every_line_of_every_real_entry_quoted_back():
    """An answer that only repeats its source can never be refused, whatever the entry
    writes: prices, dates, fault codes, version strings, ranges, phone numbers."""
    passages = _real_passages()
    assert len(passages) >= 20
    for entry_id, passage in passages.items():
        for line in passage.text.splitlines():
            assert unsupported_numbers(line, {"P1": passage}, TODAY) == set(), (entry_id, line)


def test_number_guard_refuses_a_figure_that_is_in_no_real_entry():
    passages = _real_passages()
    for case in _eval_cases():
        source = {"P1": passages[case["source"][0]]}
        assert unsupported_numbers("It is 987654.", source, TODAY, case["q"]) == {"987654"}


# -- a text model call that hangs ---------------------------------------------------


class _HangingModels:
    """Hangs on the first `hang` calls, then answers."""

    def __init__(self, hang: int) -> None:
        self.calls, self._hang = 0, hang
        self.asked: list[str] = []

    async def generate_content(self, **kwargs: object):
        import asyncio
        from types import SimpleNamespace

        self.calls += 1
        self.asked.append(str(kwargs.get("model")))
        if self.calls <= self._hang:
            await asyncio.sleep(60)
        return SimpleNamespace(text='{"ok": true}', usage_metadata=None)


def _hanging_model(monkeypatch, hang: int, **env: object) -> tuple[GeminiTextModel, _HangingModels]:
    from types import SimpleNamespace

    from voice_agent.live import answering

    monkeypatch.setattr(answering, "TEXT_CALL_SECONDS", 0.05)
    models = _HangingModels(hang)
    settings = Settings(_env_file=None, gemini_api_key="k", google_genai_use_vertexai=False, **env)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return GeminiTextModel(settings, client=client), models


async def test_a_stuck_text_call_is_given_up_and_asked_again(monkeypatch):
    model, models = _hanging_model(monkeypatch, hang=1)
    assert await model.generate_json("p", schema={}) == {"ok": True}
    assert models.calls == 2


async def test_two_stuck_text_calls_end_the_lookup_as_not_answered(monkeypatch, kb: FakeKB):
    model, models = _hanging_model(monkeypatch, hang=5)
    result = await GroundedAnswerer(kb, model).answer("q?", language="en", session_id="s1")
    assert result.answered is False and result.failed is True and models.calls == 2
    assert kb.gaps == []


async def test_a_stuck_text_call_is_asked_again_of_the_fallback_model(monkeypatch):
    model, models = _hanging_model(
        monkeypatch, hang=1, text_model="main", text_fallback_model="light"
    )
    assert await model.generate_json("p", schema={}) == {"ok": True}
    assert models.asked == ["main", "light"]
    # While the main model is slow the fallback is asked first, so nobody waits again.
    assert await model.generate_json("p", schema={}) == {"ok": True}
    assert models.asked == ["main", "light", "light"]


async def test_the_main_text_model_is_asked_first_again_after_a_while(monkeypatch):
    from voice_agent.live import answering

    model, models = _hanging_model(
        monkeypatch, hang=1, text_model="main", text_fallback_model="light"
    )
    await model.generate_json("p", schema={})
    monkeypatch.setattr(answering, "SLOW_MODEL_SECONDS", 0.0)
    model._slow_until = 0.0
    await model.generate_json("p", schema={})
    assert models.asked[-1] == "main"


class _FailingModels:
    """Raises `error` on the first `fail` calls, then answers."""

    def __init__(self, error: Exception, fail: int) -> None:
        self.asked: list[str] = []
        self._error, self._fail = error, fail

    async def generate_content(self, **kwargs: object):
        from types import SimpleNamespace

        self.asked.append(str(kwargs.get("model")))
        if len(self.asked) <= self._fail:
            raise self._error
        return SimpleNamespace(text='{"ok": true}', usage_metadata=None)


def _failing_model(error: Exception, fail: int) -> tuple[GeminiTextModel, _FailingModels]:
    from types import SimpleNamespace

    models = _FailingModels(error, fail)
    settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        google_genai_use_vertexai=False,
        text_model="main",
        text_fallback_model="light",
    )
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return GeminiTextModel(settings, client=client), models


def _api_error(code: int) -> Exception:
    from google.genai import errors

    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": "x", "status": "X"}})


async def test_a_rate_limited_text_call_is_asked_again_of_the_fallback_model():
    model, models = _failing_model(_api_error(429), fail=1)
    assert await model.generate_json("p", schema={}) == {"ok": True}
    assert models.asked == ["main", "light"]
    # The main model is still rate-limited, so the fallback is asked first for a while.
    await model.generate_json("p", schema={})
    assert models.asked[-1] == "light"


async def test_an_overloaded_server_is_asked_again_of_the_fallback_model():
    model, models = _failing_model(_api_error(503), fail=1)
    assert await model.generate_json("p", schema={}) == {"ok": True}
    assert models.asked == ["main", "light"]


async def test_a_bad_request_is_not_asked_again():
    from google.genai import errors

    model, models = _failing_model(_api_error(400), fail=1)
    with pytest.raises(errors.ClientError):
        await model.generate_json("p", schema={})
    assert models.asked == ["main"]


async def test_two_rate_limited_calls_end_the_lookup_without_a_gap(kb: FakeKB):
    model, models = _failing_model(_api_error(429), fail=5)
    result = await GroundedAnswerer(kb, model).answer("q?", language="en", session_id="s1")
    assert result.failed is True and models.asked == ["main", "light"]
    assert kb.gaps == []


class RecordingReporter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, list]] = []

    def report(self, question: str, *, language: str, nearest=None) -> None:
        self.calls.append((question, language, nearest))


async def test_unanswered_question_is_reported_with_the_closest_entries():
    import asyncio

    kb = FakeKB([chunk("warranty", score=0.4)])
    gaps = RecordingReporter()
    answerer = GroundedAnswerer(kb, FakeTextModel(), today=lambda: TODAY, gap_reporter=gaps)

    result = await answerer.answer("What is the Pulse-24 price?", language="en", session_id="s1")
    await asyncio.gather(*answerer._reports)  # the report runs in the background

    assert result.answered is False
    [(question, language, nearest)] = gaps.calls
    assert (question, language) == ("What is the Pulse-24 price?", "en")
    assert [(n.entry_id, n.score) for n in nearest] == [("warranty", 0.4)]
    assert answerer._nearest == {}


async def test_answered_question_is_not_reported():
    import asyncio

    kb = FakeKB([chunk("returns-policy")])
    gaps = RecordingReporter()
    answerer = GroundedAnswerer(
        kb, FakeTextModel(DRAFT_OK, VERIFIED), today=lambda: TODAY, gap_reporter=gaps
    )
    result = await answerer.answer("What is the return window?", language="en", session_id="s1")
    await asyncio.gather(*answerer._reports)
    assert result.answered is True and gaps.calls == []
    assert answerer._nearest == {}
