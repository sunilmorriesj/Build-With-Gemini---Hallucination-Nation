"""The rma workflow: who may send a device back, for what, and what is written when."""

from __future__ import annotations

from typing import Any

import pytest
from workflow_rig import Rig, statuses

from voice_agent.workflows.backends import OUTBOX, PICKUP_CLAIMS, PICKUPS, RESERVATIONS, RMAS
from voice_agent.workflows.registry import READBACK_MAX_WORDS, SAY_MAX_WORDS
from voice_agent.workflows.rma import read_reason
from voice_agent.workflows.roles import DEMO_APPROVER

# Delivered 3 December 2026, three days before the test date. Not a subsidy device.
NEW = "P12-700118"
# Delivered 2 December 2026 under the subsidy scheme.
SUBSIDY = "P12-700264"
# Delivered in March 2025.
OLD = "P12-483901"
DOA = {"serial": NEW, "reason": "doa", "box_and_accessories_kept": True}
REFUND = {"serial": NEW, "reason": "unwanted", "sealed_box": False}


@pytest.fixture
def rig() -> Rig:
    return Rig()


def propose(rig: Rig, slots: dict[str, Any], **more: Any) -> dict[str, Any]:
    return rig.engine.propose("rma", slots, session_id="s1", **more)


# -- slots and eligibility -----------------------------------------------------


def test_it_asks_for_the_serial_and_the_reason_and_writes_nothing(rig: Rig) -> None:
    view = propose(rig, {})

    assert view["status"] == "collecting"
    assert [slot["name"] for slot in view["missing_slots"]] == ["serial", "reason"]
    assert view["missing_slots"][0]["repeat_style"] == "digits_grouped"
    assert rig.tickets.list_tickets() == [] and rig.count(RMAS) == 0


def test_a_misheard_serial_or_an_unknown_reason_is_sent_back(rig: Rig) -> None:
    view = propose(rig, {"serial": "P12 7001 19", "reason": "because", "pickup_window": "soon"})

    bad = {item["name"]: item for item in view["invalid_slots"]}
    assert bad["serial"]["candidates"] == [NEW] and bad["serial"]["say_as"] == ["P12, 70, 01, 18"]
    assert bad["reason"]["candidates"] == ["doa", "faulty", "unwanted"]
    assert "pickup_window" in bad


@pytest.mark.parametrize(
    ("heard", "reason"),
    [
        ("doa", "doa"),
        ("Dead on arrival", "doa"),
        ("faulty", "faulty"),
        ("it stopped working", "faulty"),
        ("unwanted", "unwanted"),
        ("they want a refund", "unwanted"),
        ("blue", None),
    ],
)
def test_reasons_are_read_from_plain_words(heard: str, reason: str | None) -> None:
    assert read_reason(heard) == reason


def test_a_dead_on_arrival_replacement_needs_the_box_question_answered(rig: Rig) -> None:
    first = propose(rig, {"serial": NEW, "reason": "doa"})

    assert first["status"] == "collecting"
    assert [slot["name"] for slot in first["missing_slots"]] == ["box_and_accessories_kept"]
    assert first["eligibility"]["replace_allowed"] is True

    ready = propose(rig, {"box_and_accessories_kept": True}, plan_id=first["plan_id"])
    assert ready["status"] == "awaiting_confirmation" and "approval" not in ready
    assert ready["sources"][0]["entry_id"] == "return-and-replacement-policy"
    assert [step["name"] for step in ready["steps"]] == [
        "check_entitlement",
        "create_ticket",
        "create_rma",
        "reserve_replacement",
        "schedule_pickup",
        "notify_clinic",
    ]


@pytest.mark.parametrize(
    ("slots", "why"),
    [
        (
            {"serial": NEW, "reason": "doa", "box_and_accessories_kept": False},
            "the original box and all accessories must be kept for a replacement",
        ),
        ({"serial": OLD, "reason": "doa"}, "past the 7-day dead-on-arrival window"),
        ({"serial": OLD, "reason": "faulty"}, "repaired under warranty, not replaced"),
        ({"serial": OLD, "reason": "unwanted"}, "past the 10-day return window"),
        (
            {"serial": SUBSIDY, "reason": "unwanted", "sealed_box": True},
            "subsidy devices can be replaced if faulty, not refunded",
        ),
        ({"serial": "CP3-100388", "reason": "doa"}, "no return terms are on record"),
    ],
)
def test_a_return_the_policy_does_not_allow_is_refused_with_the_reason(
    rig: Rig, slots: dict[str, Any], why: str
) -> None:
    view = propose(rig, slots)

    assert view["status"] == "rejected" and "readback" not in view and "hash" not in view
    assert why in "; ".join(view["refused_reasons"])
    # A refused request is not a plan: it cannot be executed, and it is on record.
    outcome = rig.engine.execute(view["plan_id"], confirmation="yes")
    assert outcome["status"] == "not_confirmed"
    assert rig.tickets.list_tickets() == [] and rig.count(RMAS) == rig.count(OUTBOX) == 0
    assert rig.events(view["plan_id"]) == ["refused"]


def test_a_refusal_with_no_terms_on_record_cites_nothing_and_others_cite_the_policy(
    rig: Rig,
) -> None:
    late = propose(rig, {"serial": OLD, "reason": "doa"})
    (event,) = rig.engine.audit.events(late["plan_id"])

    assert event["kb_sources"] == ["return-and-replacement-policy@1.2.0"]
    assert propose(rig, {"serial": "CP3-100388", "reason": "doa"})["sources"] == []


def test_a_refused_plan_can_be_corrected_and_then_goes_ahead(rig: Rig) -> None:
    refused = propose(rig, {"serial": NEW, "reason": "doa", "box_and_accessories_kept": False})

    fixed = propose(rig, {"box_and_accessories_kept": True}, plan_id=refused["plan_id"])

    assert fixed["plan_id"] == refused["plan_id"] and fixed["status"] == "awaiting_confirmation"
    assert rig.events(fixed["plan_id"]) == ["refused", "proposed"]


def test_a_subsidy_device_that_was_dead_on_arrival_is_still_replaced(rig: Rig) -> None:
    view = propose(rig, {"serial": SUBSIDY, "reason": "doa", "box_and_accessories_kept": True})

    assert view["status"] == "awaiting_confirmation" and "replaced free" in view["readback"]


def test_the_model_cannot_set_the_delivery_date_the_decision_or_an_amount(rig: Rig) -> None:
    sneaky = {
        "serial": OLD,
        "reason": "doa",
        "box_and_accessories_kept": True,
        "delivery_date": "2026-12-05",
        "_decision": "refund",
        "_as_of": "2025-03-18",
        "refund_inr": 68000,
    }

    view = propose(rig, sneaky)

    assert view["status"] == "rejected"
    stored = rig.engine.get(view["plan_id"])["slots"]
    assert set(stored) == {"serial", "reason", "box_and_accessories_kept"}


# -- read-back ------------------------------------------------------------------


def test_the_replacement_readback_is_short_grouped_and_names_the_pickup(rig: Rig) -> None:
    view = rig.ready("rma", DOA)

    readback = view["readback"]
    assert readback.startswith("For P12, 70, 01, 18 at Sharma Clinic: replaced free")
    assert "within the 7-day dead-on-arrival window" in readback
    assert "book pickup for Monday 7 December morning, 10 to 12" in readback
    assert len(readback.split()) <= READBACK_MAX_WORDS
    card = view["card"]
    assert card["title"] == f"Replacement for {NEW}" and card["readback"] == readback
    assert card["fields"][0]["say_as"] == "P12, 70, 01, 18"
    assert card["chargeable_inr"] == 0 and card["amount_to_be_quoted"] is False


@pytest.mark.parametrize(
    ("sealed", "said", "shown"),
    [
        (False, "refund less 15 percent restocking fee, amount to be quoted", "less a 15 percent"),
        (True, "full refund, amount to be quoted", "in full"),
    ],
)
def test_a_refund_states_the_fee_from_the_policy_and_never_an_amount(
    rig: Rig, sealed: bool, said: str, shown: str
) -> None:
    view = rig.ready("rma", {**REFUND, "sealed_box": sealed})

    assert said in view["readback"] and "rupees" not in view["readback"]
    assert view["readback"].endswith("This needs supervisor approval first.")
    assert len(view["readback"].split()) <= READBACK_MAX_WORDS
    refund = next(f for f in view["card"]["fields"] if f["label"] == "Refund")
    assert refund["value"].startswith("To be quoted") and shown in refund["value"]
    assert view["card"]["amount_to_be_quoted"] is True
    assert "reserve_replacement" not in [step["name"] for step in view["steps"]]


def test_a_preferred_pickup_window_is_used(rig: Rig) -> None:
    view = rig.ready("rma", {**DOA, "pickup_window": "2026-12-09 afternoon"})

    assert "Wednesday 9 December afternoon, 2 to 4" in view["readback"]


# -- execution --------------------------------------------------------------------


def test_the_happy_path_makes_one_record_per_step(rig: Rig) -> None:
    outcome = rig.run("rma", DOA)

    assert outcome["status"] == "done"
    assert [(r["step"], r.get("ref")) for r in outcome["results"]] == [
        ("check_entitlement", None),
        ("create_ticket", "TKT-0001"),
        ("create_rma", "RMA-0001"),
        ("reserve_replacement", "RSV-0001"),
        ("schedule_pickup", "PCK-0001"),
        ("notify_clinic", "NTF-0001"),
    ]
    rma = rig.store.get(RMAS, "RMA-0001")
    assert (rma["serial"], rma["decision"], rma["status"]) == (NEW, "replace", "open")
    assert rma["refund_inr"] is None and rma["ticket_id"] == "TKT-0001"
    ticket = rig.tickets.get_ticket("TKT-0001")
    assert ticket.asset_serial == NEW and ticket.customer == "Sharma Clinic"
    held = rig.store.get(RESERVATIONS, "RSV-0001")
    assert held["part"] == "pulsekit-p12" and "expires_at" not in held  # an allocation
    assert rig.store.get(OUTBOX, "NTF-0001")["template"] == "return_replace"
    assert "RMA-0001" in outcome["say"] and "within 3 working days of pickup" in outcome["say"]
    assert len(outcome["say"].split()) <= SAY_MAX_WORDS


def test_executing_twice_writes_nothing_more(rig: Rig) -> None:
    view = rig.ready("rma", DOA)

    first = rig.engine.execute(view["plan_id"], confirmation="yes")
    second = rig.engine.execute(view["plan_id"], confirmation="yes")

    assert second == first
    assert len(rig.tickets.list_tickets()) == rig.count(RMAS) == rig.count(PICKUPS) == 1


def test_the_audit_log_cites_the_return_policy(rig: Rig) -> None:
    view = rig.ready("rma", DOA)
    rig.engine.execute(view["plan_id"], confirmation="haan, kar do")

    events = rig.engine.audit.events(view["plan_id"])

    assert events[0]["event"] == "proposed" and events[1]["confirm_utterance"] == "haan, kar do"
    assert events[0]["kb_sources"] == ["return-and-replacement-policy@1.2.0"]
    checked = next(e for e in events if e["event"] == "step_done")
    assert (
        checked["step"] == "check_entitlement"
        and checked["kb_sources"] == (events[0]["kb_sources"])
    )
    assert events[-1]["event"] == "notified" and rig.engine.audit.verify(view["plan_id"])


def test_a_failed_critical_step_undoes_the_ticket_the_return_and_the_holds(rig: Rig) -> None:
    def no_gateway(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("sms gateway at 10.0.0.7 refused the connection")

    rig.engine.ops.queue_message = no_gateway  # type: ignore[method-assign]
    view = rig.ready("rma", DOA)

    outcome = rig.engine.execute(view["plan_id"], confirmation="yes")

    assert outcome["status"] == "failed"
    assert statuses(outcome) == {
        "check_entitlement": "done",
        "create_ticket": "compensated",
        "create_rma": "compensated",
        "reserve_replacement": "compensated",
        "schedule_pickup": "compensated",
        "notify_clinic": "failed",
    }
    assert rig.tickets.get_ticket("TKT-0001").status == "cancelled"
    assert rig.store.get(RMAS, "RMA-0001")["status"] == "void"  # kept, not deleted
    assert rig.store.get(RESERVATIONS, "RSV-0001")["status"] == "released"
    assert rig.store.get(PICKUPS, "PCK-0001")["status"] == "cancelled"
    assert rig.count(PICKUP_CLAIMS) == rig.count(OUTBOX) == 0
    undone = [
        e["step"] for e in rig.engine.audit.events(view["plan_id"]) if e["event"] == "compensated"
    ]
    assert undone == ["schedule_pickup", "reserve_replacement", "create_rma", "create_ticket"]
    assert "10.0.0.7" not in str(outcome) and "nothing was booked" in outcome["say"]


def test_no_replacement_in_stock_gives_a_partial_plan_on_backorder(rig: Rig) -> None:
    for _ in range(2):  # the demo depot holds two devices
        rig.engine.ops.reserve_part("pulsekit-p12", "RMA-9999", near="blr", hold_hours=None)

    outcome = rig.run("rma", DOA)

    assert outcome["status"] == "partial"
    assert statuses(outcome)["reserve_replacement"] == "done"
    assert "the replacement is on backorder" in outcome["say"]
    assert rig.store.get(OUTBOX, "NTF-0001") is not None  # the clinic is still told


def test_no_free_pickup_is_left_to_the_service_desk_and_noted_on_the_ticket(rig: Rig) -> None:
    rig.engine.ops.free_pickups = lambda *_a, **_k: []  # type: ignore[method-assign]
    view = rig.ready("rma", DOA)
    assert "ask the service desk to arrange the pickup" in view["readback"]

    outcome = rig.engine.execute(view["plan_id"], confirmation="yes")

    assert outcome["status"] == "partial" and statuses(outcome)["schedule_pickup"] == "failed"
    assert "no courier pickup is free this week" in rig.tickets.get_ticket("TKT-0001").notes[0]
    assert rig.store.get(OUTBOX, "NTF-0001")["template"] == "return_replace_pickup_to_follow"
    assert "The service desk will arrange the pickup" in outcome["say"]


def test_two_returns_never_get_the_same_pickup(rig: Rig) -> None:
    first = rig.run("rma", DOA)
    second = rig.run("rma", {**DOA, "serial": SUBSIDY})

    slots = {rig.store.get(PICKUPS, f"PCK-000{n}")["slot_id"] for n in (1, 2)}
    assert first["status"] == second["status"] == "done" and len(slots) == 2


def test_a_device_with_a_return_already_open_is_not_returned_twice(rig: Rig) -> None:
    waiting = rig.ready("rma", DOA)  # read back, not yet confirmed
    rig.run("rma", DOA)

    again = propose(rig, DOA, plan_id=None)
    late = rig.engine.execute(waiting["plan_id"], confirmation="yes")

    assert again["status"] == "rejected"
    assert again["refused_reasons"] == ["a return is already open for this device: RMA-0001"]
    # The plan that was read back before the other one ran fails, and leaves nothing behind.
    assert late["status"] == "failed" and statuses(late)["create_ticket"] == "compensated"
    assert rig.count(RMAS) == 1 and rig.tickets.get_ticket("TKT-0002").status == "cancelled"


def test_status_reads_a_return_and_its_pickup(rig: Rig) -> None:
    rig.run("rma", DOA)

    assert rig.engine.status("rma-0001") == {
        "kind": "return",
        "ref": "RMA-0001",
        "status": "open",
        "summary": f"{NEW}: replace",
    }
    assert rig.engine.status("PCK-0001")["summary"] == "Monday 7 December morning, 10 to 12"


# -- a refund waits for sign-off (the state machine is tested in test_approvals.py) -----


def test_a_refund_runs_only_after_approval_and_is_judged_on_the_day_it_was_asked(
    rig: Rig,
) -> None:
    view = rig.ready("rma", REFUND)
    waiting = rig.engine.execute(view["plan_id"], confirmation="yes")
    assert waiting["status"] == "pending_approval" and rig.count(RMAS) == 0

    rig.wait(days=14)  # the 10-day return window closes while it waits
    outcome = rig.engine.approve(view["plan_id"], approver=DEMO_APPROVER)

    assert outcome["status"] == "done" and "reserve_replacement" not in statuses(outcome)
    rma = rig.store.get(RMAS, "RMA-0001")
    assert (rma["decision"], rma["restocking_fee_percent"], rma["refund_inr"]) == (
        "refund",
        15,
        None,
    )
    assert rig.store.get(OUTBOX, "NTF-0001")["template"] == "return_refund"
    assert "within 10 working days" in outcome["say"] and "will be quoted" in outcome["say"]
    assert "rupees" not in outcome["say"] and len(outcome["say"].split()) <= SAY_MAX_WORDS


def test_the_return_demo_devices_stay_just_delivered_on_a_later_day(rig: Rig) -> None:
    rig.wait(days=30)  # 5 January 2027: the stored delivery date is a month old

    view = propose(rig, {"serial": NEW, "reason": "doa"})

    assert view["eligibility"]["replace_allowed"] is True
    device = rig.engine.ops.asset(NEW)
    assert device is not None and str(device.delivery_date) == "2027-01-02"
    # Older demo devices keep their dates: their warranty stories depend on them.
    old = rig.engine.ops.asset(OLD)
    assert old is not None and str(old.delivery_date) == "2025-03-17"
