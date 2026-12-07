"""Grounded answering: retrieve, draft from passages only, verify, then answer or log a gap."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from google import genai
from google.genai import errors, types

from voice_agent.clock import local_today
from voice_agent.config import Settings
from voice_agent.contracts import (
    GroundedAnswer,
    KnowledgeBase,
    RetrievedChunk,
    Source,
    TextModel,
)
from voice_agent.genai_client import make_client
from voice_agent.kb.gap_issues import GapReporter, Nearest
from voice_agent.live import usage

logger = logging.getLogger(__name__)

# Stable Flash model, listed for both the Gemini Developer API
# (https://ai.google.dev/gemini-api/docs/models) and Vertex AI
# (https://cloud.google.com/vertex-ai/generative-ai/docs/models).
DEFAULT_TEXT_MODEL = "gemini-3.8-flash"
# On Vertex AI, gemini-3.8-flash is served only from the "global" endpoint, which returned
# 504s after ~10 s in testing (Dec 2026). This model answers in about 1 s from asia-south1.
DEFAULT_VERTEX_TEXT_MODEL = "gemini-3.5-flash"
# Asked instead when the text model does not answer in time. On 6 Dec 2026 gemini-3.5-flash
# took 10 to 25 s or hung in every region tried, while this one kept answering in about 1 s.
DEFAULT_VERTEX_FALLBACK_TEXT_MODEL = "gemini-3.5-flash-lite"
# Checks the draft on Vertex AI unless VERIFIER_MODEL names another model. With it the
# eval of 6 Dec 2026 scored 38/39 with no wrong answer given (docs/unit-economics.md).
DEFAULT_VERTEX_VERIFIER_MODEL = "gemini-3.5-flash-lite"

# Retrieval scores are similarities in [0, 1]; passages below this are treated as irrelevant.
DEFAULT_MIN_SCORE = (
    0.62  # Gemini embeddings: relevant passages score 0.72+, unrelated ones under 0.6
)

# An entry that stops applying within this many days is answered together with what
# replaces it, so the listener hears the change coming: "38,000 now; 41,500 from 1 January".
CHANGE_NOTICE_DAYS = 60

DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "used_passage_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answerable", "answer", "used_passage_ids"],
}

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["supported", "unsupported_claims"],
}

_DRAFT_PROMPT = """\
You answer questions for field and support staff using ONLY the approved passages below.

Rules:
- Use only facts stated in the passages. No outside knowledge, no assumptions.
- If the passages do not contain the answer, set "answerable" to false and "answer" to "".
- Passages come from documents, resolved tickets, wiki pages and chat threads. When more than
  one passage is relevant, combine them into one coherent answer.
- Passages may cover different products. If the question does not name a product and the
  passages answer it for more than one, give the answer for each product and name the
  product with each value. Never mix one product's facts into another's.
- The answer must be right on {day}. A passage marked "NOT IN FORCE" only starts to apply
  on the later date it states: never give what it says as the answer for {day}. If it
  changes the answer you are giving, give the answer in force first, then say what it
  changes to and from which date.
- Some passages have a "Facts:" line of exact values. Take numbers from it as written: do
  not round, convert or estimate them, and say the unit.
- Otherwise write a short answer in plain English (1 to 3 sentences, suitable for being
  spoken aloud) and list in "used_passage_ids" the ids of every passage you relied on.

Question: {question}

Passages:
{passages}
"""

_VERIFY_PROMPT = """\
You are a strict fact checker. Decide whether EVERY claim in the draft answer is directly
supported by the passages below. Numbers, names, conditions and units must match exactly.
The draft must also actually address the question.

Set "supported" to true only if nothing in the draft goes beyond the passages. List each
claim that is not supported in "unsupported_claims".

Question: {question}

Draft answer: {answer}

Passages:
{passages}
"""


def _spoken(day: date) -> str:
    """A date the way the entries and a spoken answer write it: 1 January 2027."""
    return f"{day.day} {day:%B %Y}"


def _starts_after(chunk: RetrievedChunk, day: date) -> bool:
    return bool(chunk.effective_from) and date.fromisoformat(chunk.effective_from) > day


def _validity(chunk: RetrievedChunk, day: date) -> str:
    """What the reader must know about when this passage applies, relative to `day`."""
    if _starts_after(chunk, day):
        starts = _spoken(date.fromisoformat(chunk.effective_from or ""))
        return f"; NOT IN FORCE on {_spoken(day)}: applies only from {starts}"
    if chunk.effective_to:
        return f"; in force until {_spoken(date.fromisoformat(chunk.effective_to))}"
    return ""


def _facts_line(chunk: RetrievedChunk) -> str:
    """The entry's exact values on one line: "Facts: list_price_inr=38000 INR; ..."."""
    if not chunk.facts:
        return ""
    shown = []
    for key, value in chunk.facts.items():
        text = str(value).lower() if isinstance(value, bool) else str(value)
        unit = chunk.fact_units.get(key)
        shown.append(f"{key}={text} {unit}" if unit else f"{key}={text}")
    return "Facts: " + "; ".join(shown) + "\n"


def _format_passages(passages: dict[str, RetrievedChunk], day: date) -> str:
    return "\n\n".join(
        f"[{pid}] {chunk.title} (v{chunk.version}, source: {chunk.source_type}"
        f"{_validity(chunk, day)})\n{_facts_line(chunk)}{chunk.text}"
        for pid, chunk in passages.items()
    )


def _change_day(chunks: list[RetrievedChunk], day: date) -> date | None:
    """The first day after one of these passages stops applying, if that is coming soon."""
    ends = [date.fromisoformat(chunk.effective_to) for chunk in chunks if chunk.effective_to]
    soon = [end for end in ends if day <= end <= day + timedelta(days=CHANGE_NOTICE_DAYS)]
    return min(soon) + timedelta(days=1) if soon else None


# A number as written in an answer or a passage: digits, with "," or "." between digits,
# and the scale word after it if there is one ("1.45 lakh").
_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}
_NUMBER = re.compile(rf"([0-9]+(?:[.,][0-9]+)*)(?:[ -]?({'|'.join(_SCALES)})\b)?", re.IGNORECASE)
# One number, with or without thousands separators (1,45,000 is the Indian grouping).
_ONE_NUMBER = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]+)(?:\.[0-9]+)?")
_UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_WORDS = {word: number for number, word in enumerate(_UNITS)} | {
    word: 10 * tens
    for tens, word in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"], start=2
    )
}
_WORD = re.compile(r"[a-z]+")


def _plain(number: Decimal) -> str:
    """One spelling per value: 38000, not 38,000 or 38000.00; 2.5, not 2.50; 1, not 01."""
    if number == number.to_integral_value():
        return str(int(number))
    return format(number.normalize(), "f")


def _values(written: str) -> list[Decimal]:
    """The value of one run of digits; its parts, when it is not one number ("1.2.0")."""
    if _ONE_NUMBER.fullmatch(written):
        return [Decimal(written.replace(",", ""))]
    return [Decimal(part) for part in re.split("[.,]", written)]


def _stated(text: str) -> set[str]:
    """The numbers a text states in digits. "1.45 lakh" states 145000, not 1.45."""
    found: set[str] = set()
    for written, scale in _NUMBER.findall(text):
        factor = _SCALES[scale.lower()] if scale else 1
        found.update(_plain(value * factor) for value in _values(written))
    return found


def _readable_as(text: str) -> set[str]:
    """Every number the text can fairly be read as stating: more forms than `_stated`.

    Adds numbers written as words up to ninety-nine ("two", "twenty-four", "three
    hundred"), so an answer that says "2" for a passage's "two" is not refused.
    """
    found = _stated(text)
    words = _WORD.findall(text.lower())
    for position, word in enumerate(words):
        if word not in _WORDS:
            continue
        value = _WORDS[word]
        following = words[position + 1] if position + 1 < len(words) else ""
        if value >= 20 and 0 < _WORDS.get(following, 0) < 10:  # "twenty four", "twenty-four"
            found.add(str(value + _WORDS[following]))
        if following in _SCALES:
            found.add(str(value * _SCALES[following]))
        found.add(str(value))
    return found


def unsupported_numbers(
    answer: str,
    passages: dict[str, RetrievedChunk],
    day: date | None = None,
    question: str = "",
) -> set[str]:
    """Numbers the answer states in digits that appear nowhere in the passages it cites.

    The deterministic number guard. A figure that is in no cited passage (text, Facts line
    or validity header) cannot be supported by them, so the draft is refused; this catches
    rounding such as "about 40 thousand" for 38000. It never accepts anything: a draft
    that passes is spoken only if the verifier model also supports it. Because both checks
    can only refuse, running this one first gives the same answers as running it after the
    verifier, and saves the verifier call.

    Form is not content: thousands separators (Western or Indian), trailing zeros, scale
    words and numbers the passage writes as words all compare equal. The day the answer is
    for and numbers the question itself states are not claims, so they pass too.
    """
    day = day or local_today()
    known = (
        _readable_as(_format_passages(passages, day))
        | _readable_as(_spoken(day))
        | _readable_as(day.isoformat())
        | _readable_as(question)
    )
    return _stated(answer) - known


def _sources(chunks: list[RetrievedChunk]) -> list[Source]:
    """One Source per entry, in first-use order."""
    seen: dict[str, Source] = {}
    for chunk in chunks:
        seen.setdefault(
            chunk.entry_id,
            Source(
                entry_id=chunk.entry_id,
                title=chunk.title,
                version=chunk.version,
                path=chunk.path,
                source_type=chunk.source_type,
                source_ref=chunk.source_ref,
                effective_from=chunk.effective_from,
                effective_to=chunk.effective_to,
                facts=chunk.facts,
            ),
        )
    return list(seen.values())


class GroundedAnswerer:
    """Answers only from approved passages, and only after a verifier pass."""

    def __init__(
        self,
        kb: KnowledgeBase,
        text_model: TextModel,
        *,
        verifier_model: TextModel | None = None,
        number_check: bool = False,
        top_k: int = 4,
        min_score: float = DEFAULT_MIN_SCORE,
        today: Callable[[], date] = local_today,
        gap_reporter: GapReporter | None = None,
    ) -> None:
        self._kb = kb
        self._text_model = text_model
        # The verifier can be a cheaper model than the one that drafts. It is never
        # skipped for an answer that is spoken: no verdict, no answer.
        self._verifier_model = verifier_model or text_model
        self._number_check = number_check
        self._top_k = top_k
        self._min_score = min_score
        self._today = today
        self._gap_reporter = gap_reporter
        # The best entries found for a question, kept until the answer is known, for the
        # content-missing issue; and the reports still running in the background.
        self._nearest: dict[str, list[Nearest]] = {}
        self._reports: set[asyncio.Task[None]] = set()

    async def answer(
        self, question: str, *, language: str, session_id: str, as_of: date | None = None
    ) -> GroundedAnswer:
        """Answer for the day `as_of` (default: today), from the entries in force then."""
        try:
            result = await self._pipeline(question, as_of or self._today())
        except Exception:
            logger.exception("answer pipeline failed")
            # Nothing was checked, so this is not a gap in the knowledge: the agent says it
            # could not check, and the question is not logged for the content team.
            result = GroundedAnswer(
                answered=False, failed=True, reason="The lookup could not be completed."
            )
        nearest = self._nearest.pop(question, [])
        if not result.answered and not result.failed:
            await self._log_gap(question, language=language, session_id=session_id)
            self._report_gap(question, language, nearest)
        return result

    def _report_gap(self, question: str, language: str, nearest: list[Nearest]) -> None:
        """Open or update the content-missing issue in the background: never delays the answer."""
        if self._gap_reporter is None:
            return
        task = asyncio.create_task(
            asyncio.to_thread(
                self._gap_reporter.report, question, language=language, nearest=nearest
            )
        )
        self._reports.add(task)
        task.add_done_callback(self._reports.discard)

    async def _retrieve(
        self, question: str, day: date, *, note: bool = False
    ) -> list[RetrievedChunk]:
        # Whole entries, not single sections: the section that matched best is not always
        # the one that holds the fact.
        usage.record_lookup()
        chunks = await asyncio.to_thread(
            self._kb.search, question, top_k=self._top_k, whole_entries=True, as_of=day
        )
        if note:
            self._nearest[question] = [Nearest(c.entry_id, c.score) for c in chunks[:3]]
        return [c for c in chunks if c.score >= self._min_score]

    async def _upcoming(
        self, question: str, day: date, current: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Entries that take over soon from the ones answering for `day`, if any."""
        change_day = _change_day(current, day)
        if change_day is None:
            return []
        try:
            later = await self._retrieve(question, change_day)
        except Exception:
            # The answer for `day` does not depend on this; it only loses the notice.
            logger.exception("could not look up what applies from %s", change_day)
            return []
        known = {chunk.entry_id for chunk in current}
        return [c for c in later if c.entry_id not in known and _starts_after(c, day)]

    async def _pipeline(self, question: str, day: date) -> GroundedAnswer:
        relevant = await self._retrieve(question, day, note=True)
        if not relevant:
            return GroundedAnswer(answered=False, reason="No relevant approved passage found.")
        relevant += await self._upcoming(question, day, relevant)
        passages = {f"P{i}": chunk for i, chunk in enumerate(relevant, start=1)}

        draft = await self._text_model.generate_json(
            _DRAFT_PROMPT.format(
                question=question, day=_spoken(day), passages=_format_passages(passages, day)
            ),
            schema=DRAFT_SCHEMA,
        )
        answer = str(draft.get("answer") or "").strip()
        used_ids = [pid for pid in draft.get("used_passage_ids") or [] if pid in passages]
        if not draft.get("answerable") or not answer:
            return GroundedAnswer(
                answered=False, reason="The approved passages do not contain the answer."
            )
        if not used_ids:
            return GroundedAnswer(answered=False, reason="The draft answer cited no passage.")
        used = {pid: passages[pid] for pid in dict.fromkeys(used_ids)}
        if all(_starts_after(chunk, day) for chunk in used.values()):
            # What applies later can be added to an answer, but is never the answer itself.
            return GroundedAnswer(
                answered=False, reason="The draft answer relied only on entries not yet in force."
            )

        if self._number_check and (missing := unsupported_numbers(answer, used, day, question)):
            # Refusing is always safe, and it saves the verifier call.
            logger.info("draft refused before the verifier: numbers not in passages %s", missing)
            return GroundedAnswer(
                answered=False, reason="The draft answer failed verification against its sources."
            )
        verdict = await self._verifier_model.generate_json(
            _VERIFY_PROMPT.format(
                question=question, answer=answer, passages=_format_passages(used, day)
            ),
            schema=VERIFY_SCHEMA,
        )
        if verdict.get("supported") is not True or verdict.get("unsupported_claims"):
            return GroundedAnswer(
                answered=False, reason="The draft answer failed verification against its sources."
            )
        return GroundedAnswer(answered=True, answer=answer, sources=_sources(list(used.values())))

    async def _log_gap(self, question: str, *, language: str, session_id: str) -> None:
        try:
            await asyncio.to_thread(
                self._kb.log_gap, question, language=language, session_id=session_id
            )
        except Exception:
            logger.exception("could not log content gap")


# How long one text model call may take, and how many times it is tried.
TEXT_CALL_SECONDS = 10.0
TEXT_CALL_ATTEMPTS = 2
# After the text model times out, the fallback model is asked first for this long, so one
# slow spell costs one wait and not one per call.
SLOW_MODEL_SECONDS = 300.0


def _busy(exc: errors.APIError) -> bool:
    """True for a rate limit (429) or a server error (5xx): worth asking another model."""
    return exc.code == 429 or (exc.code or 0) >= 500


class GeminiTextModel:
    """`contracts.TextModel` backed by google-genai structured JSON output."""

    def __init__(
        self, settings: Settings, *, model: str = "", client: genai.Client | None = None
    ) -> None:
        self._settings = settings
        default = DEFAULT_VERTEX_TEXT_MODEL if settings.use_vertexai else DEFAULT_TEXT_MODEL
        self._model = model or settings.text_model or default
        fallback = settings.text_fallback_model or (
            DEFAULT_VERTEX_FALLBACK_TEXT_MODEL if settings.use_vertexai else ""
        )
        if fallback == self._model:
            # This is the lighter model itself (the verifier): its second try goes to the
            # main text model, so one model having a slow spell never ends a lookup.
            fallback = settings.text_model or default
        # No fallback (or the same model) means the second try asks the same model again.
        self._fallback = fallback if fallback != self._model else ""
        self._slow_until = 0.0
        self._client = client

    def _models_to_try(self) -> list[str]:
        if not self._fallback:
            return [self._model] * TEXT_CALL_ATTEMPTS
        if time.monotonic() < self._slow_until:
            return [self._fallback, self._model]
        return [self._model, self._fallback]

    async def generate_json(self, prompt: str, *, schema: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:  # created lazily so the app can start unconfigured
            self._client = make_client(
                self._settings, location=self._settings.text_location or None
            )
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
            # These are short extraction and checking tasks; thinking adds
            # seconds of latency before the agent can speak.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        # A call normally answers in a second or two, but now and then one hangs. The user
        # is waiting on a voice line, so give up on a stuck call and ask once more; if that
        # hangs too the TimeoutError ends the lookup and the agent says it could not check.
        # The second try goes to the fallback model when there is one.
        models = self._models_to_try()
        for attempt, model in enumerate(models):
            try:
                async with asyncio.timeout(TEXT_CALL_SECONDS):
                    response = await self._client.aio.models.generate_content(
                        model=model, contents=prompt, config=config
                    )
                break
            except (TimeoutError, errors.APIError) as exc:
                # A rate limit (429) or an overloaded server (5xx) is treated like a hang:
                # the quota is per model, so the fallback usually still answers. Any other
                # error (a bad request, a refused key) would fail again, so it ends the lookup.
                if isinstance(exc, errors.APIError) and not _busy(exc):
                    raise
                reason = "timed out" if isinstance(exc, TimeoutError) else f"busy ({exc.code})"
                logger.warning("text model %s %s (attempt %d)", model, reason, attempt + 1)
                if model == self._model and self._fallback:
                    self._slow_until = time.monotonic() + SLOW_MODEL_SECONDS
                if attempt + 1 == len(models):
                    raise
        usage.record_text_call(model, getattr(response, "usage_metadata", None))
        data = json.loads(response.text or "")
        if not isinstance(data, dict):
            raise TypeError("text model did not return a JSON object")
        return data


def verifier_from_settings(settings: Settings) -> TextModel | None:
    """The model that checks drafts: VERIFIER_MODEL, or on Vertex AI the lighter default.

    None means "verify with the text model" (the Developer API without VERIFIER_MODEL).
    """
    model = settings.verifier_model or (
        DEFAULT_VERTEX_VERIFIER_MODEL if settings.use_vertexai else ""
    )
    return GeminiTextModel(settings, model=model) if model else None
