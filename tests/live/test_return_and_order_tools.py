"""Returns, consumable orders and sign-off through the model's tools.

The confirmation gate is the same one the engineer-visit plans use (test_plan_tools.py);
these tests check the new workflows sit behind it, and that sign-off is an extra
condition after the user's yes, never a way round it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from conftest import FakeKB, FakeTickets
from voice_agent.contracts import GroundedAnswer
from voice_agent.live import ToolDispatcher
from voice_agent.live.tools import FUNCTION_DECLARATIONS
from voice_agent.workflows.catalog import MODEL_WORKFLOWS, WORKFLOWS
from voice_agent.workflows.docstore import SqliteDocStore
from voice_agent.workflows.engine import PlanEngine
from voice_agent.workflows.facts import load_facts
from voice_agent.workflows.roles import DEMO_APPROVER

DOA = {"serial": "P12-700118", "reason": "doa", "box_and_accessories_kept": True}
REFUND = {"serial": "P12-700118", "reason": "unwanted", "sealed_box": False}
# The demo device P12-700118 was delivered on 3 December 2026, so its return rules depend
# on the day. The tests run on a fixed day inside the dead-on-arrival window.
NOON = datetime(2026, 12, 6, 6, 30, tzinfo=UTC)  # 6 December 2026, midday in India
ORDER = {"clinic_id": "Sharma Clinic", "items": [{"part_number": "EL-50", "qty": 4}]}


class NoAnswers:
    async def answer(self, question: str, *, language: str, session_id: str) -> GroundedAnswer:
        return GroundedAnswer(answered=False, reason="none")


@pytest.fixture
def events() -> list[dict[str, Any]]:
    return []


def make(tickets: FakeTickets, events: list[dict[str, Any]]) -> ToolDispatcher:
    async def emit(event: dict[str, Any]) -> None:
        json.dumps(event)  # every event must be JSON-serialisable
        events.append(event)

    plans = PlanEngine(tickets, SqliteDocStore(), load_facts(), clock=lambda: NOON)
    return ToolDispatcher(FakeKB(), tickets, NoAnswers(), "s1", "hi", emit, plans=plans)


def of_type(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [event for event in events if event["type"] == kind]


async def propose(tools: ToolDispatcher, workflow: str, slots: dict[str, Any], **more: Any):
    return await tools.dispatch("propose_plan", {"workflow": workflow, "slots": slots, **more})


def agree(tools: ToolDispatcher, words: str = "Haan, kar do.") -> None:
    """The agent reads the plan back, then the user answers."""
    tools.confirmations.agent_spoke()
    tools.confirmations.user_said(words)


async def execute(tools: ToolDispatcher, plan_id: str) -> dict[str, Any]:
    return await tools.dispatch("execute_plan", {"plan_id": plan_id})


def test_the_model_is_offered_every_workflow_it_may_start_and_their_slots():
    (declared,) = [d for d in FUNCTION_DECLARATIONS if d.name == "propose_plan"]
    properties = declared.parameters_json_schema["properties"]

    assert properties["workflow"]["enum"] == ["fault_to_visit", "rma", "consumables_reorder"]
    assert tuple(properties["workflow"]["enum"]) == MODEL_WORKFLOWS
    offered = set(properties["slots"]["properties"])
    assert offered == {name for flow in MODEL_WORKFLOWS for name in WORKFLOWS[flow].slot_names}
    # Nothing the engine works out can be sent: no price, total, decision or date.
    assert not offered & {"price", "total_inr", "decision", "delivery_date", "refund_inr"}
    assert properties["slots"]["properties"]["items"]["items"]["required"] == [
        "part_number",
        "qty",
    ]


async def test_a_return_is_read_back_confirmed_and_then_carried_out(tickets, events):
    tools = make(tickets, events)

    asked = await propose(tools, "rma", {"serial": "P12 7001 18", "reason": "doa"})
    assert asked["missing_slots"][0]["name"] == "box_and_accessories_kept"
    assert of_type(events, "confirm") == []

    ready = await propose(tools, "rma", {"box_and_accessories_kept": True})  # no plan_id sent
    assert ready["plan_id"] == asked["plan_id"]
    assert ready["status"] == "awaiting_confirmation" and "replaced free" in ready["readback"]
    (card,) = of_type(events, "confirm")
    assert card["kind"] == "rma" and card["details"]["title"] == "Replacement for P12-700118"

    early = await execute(tools, asked["plan_id"])
    assert early["status"] == "not_confirmed" and tickets.tickets == []

    agree(tools)
    done = await execute(tools, asked["plan_id"])
    assert done["status"] == "done" and "RMA-0001" in done["say"] and len(tickets.tickets) == 1
    assert (await tools.dispatch("get_status", {"ref": "RMA-0001"}))["kind"] == "return"
    json.dumps(done)


async def test_a_return_the_policy_refuses_opens_no_card_and_cannot_be_executed(tickets, events):
    tools = make(tickets, events)

    result = await propose(tools, "rma", {"serial": "P12-483901", "reason": "unwanted"})

    assert result["status"] == "rejected" and "readback" not in result
    assert "past the 10-day return window" in result["refused_reasons"][0]
    assert "cannot be done as asked" in result["instruction"]
    assert of_type(events, "confirm") == [] and tools.confirmations.pending is None
    (frame,) = of_type(events, "plan_refused")
    assert frame["plan_id"] == result["plan_id"] and frame["workflow"] == "rma"
    assert frame["reasons"] == result["refused_reasons"]
    assert frame["sources"][0]["entry_id"] == "return-and-replacement-policy"
    # Even with a yes on record, a refused request has nothing to run.
    agree(tools)
    assert (await execute(tools, result["plan_id"]))["status"] == "not_confirmed"
    assert tickets.tickets == []


async def test_a_plan_that_becomes_refused_closes_its_card(tickets, events):
    tools = make(tickets, events)
    ready = await propose(tools, "rma", DOA)
    card_id = tools.confirmations.pending.id
    agree(tools)

    refused = await propose(
        tools, "rma", {"box_and_accessories_kept": False}, plan_id=ready["plan_id"]
    )

    assert refused["status"] == "rejected"
    assert {"type": "confirm_done", "id": card_id, "outcome": "replaced"} in events
    assert (await execute(tools, ready["plan_id"]))["status"] == "not_confirmed"
    assert tickets.tickets == []


async def test_a_refund_still_needs_the_users_yes_and_then_only_waits_for_approval(tickets, events):
    tools = make(tickets, events)
    proposed = await propose(tools, "rma", REFUND)
    plan_id = proposed["plan_id"]
    assert proposed["approval"]["approver_role"] == "supervisor"
    assert proposed["readback"].endswith("This needs supervisor approval first.")
    (card,) = of_type(events, "confirm")
    assert card["details"]["approval"]["reason"] == "a refund needs supervisor approval"

    # Without the yes it is not even sent for approval.
    early = await execute(tools, plan_id)
    assert early["status"] == "not_confirmed"
    assert tools._plans.get(plan_id)["status"] == "awaiting_confirmation"
    assert tools._plans.pending_approvals() == []

    agree(tools)
    result = await execute(tools, plan_id)

    assert result["status"] == "pending_approval" and result["results"] == []
    assert plan_id in result["say"] and "waiting for a supervisor" in result["instruction"]
    assert tickets.tickets == [] and of_type(events, "plan_step") == []
    (action,) = of_type(events, "action")
    assert action["record"]["status"] == "pending_approval"
    assert action["record"]["approval"]["reason"] == "a refund needs supervisor approval"
    json.dumps(result)

    # Asking again, with or without another yes, runs nothing.
    agree(tools)
    again = await execute(tools, plan_id)
    assert again["status"] == "pending_approval" and tickets.tickets == []
    assert (await propose(tools, "rma", REFUND, plan_id=plan_id))["plan_id"] != plan_id
    status = await tools.dispatch("get_status", {"ref": plan_id})
    assert status["status"] == "pending_approval"


async def test_once_approved_the_plan_runs_and_the_session_can_ask_how_it_went(tickets, events):
    tools = make(tickets, events)
    plan_id = (await propose(tools, "rma", REFUND))["plan_id"]
    agree(tools)
    await execute(tools, plan_id)

    tools._plans.approve(plan_id, approver=DEMO_APPROVER)  # on the server, not by the model

    assert len(tickets.tickets) == 1
    after = await execute(tools, plan_id)  # a repeat reports the outcome and writes nothing
    assert after["status"] == "done" and "RMA-0001" in after["say"] and len(tickets.tickets) == 1
    assert (await tools.dispatch("get_status", {"ref": plan_id}))["status"] == "done"


async def test_the_model_has_no_tool_that_approves(tickets, events):
    tools = make(tickets, events)
    plan_id = (await propose(tools, "rma", REFUND))["plan_id"]
    agree(tools)
    await execute(tools, plan_id)

    assert not [d.name for d in FUNCTION_DECLARATIONS if "approv" in d.name]
    for name in ("approve_plan", "approve", "decline_plan"):
        result = await tools.dispatch(name, {"plan_id": plan_id})
        assert "Unknown tool" in result["error"]
    assert tools._plans.get(plan_id)["status"] == "pending_approval" and tickets.tickets == []


async def test_a_waiting_plan_can_be_withdrawn_by_the_session_that_made_it(tickets, events):
    tools = make(tickets, events)
    plan_id = (await propose(tools, "rma", REFUND))["plan_id"]
    agree(tools)
    await execute(tools, plan_id)

    result = await tools.dispatch("cancel_plan", {"plan_id": plan_id})

    assert result == {"plan_id": plan_id, "status": "cancelled"}
    assert tools._plans.pending_approvals() == [] and tickets.tickets == []


async def test_an_order_is_priced_by_the_server_and_placed_after_a_yes(tickets, events):
    tools = make(tickets, events)
    sneaky = {**ORDER, "items": [{"part_number": "EL-50", "qty": 4, "price": 1}], "total_inr": 4}

    proposed = await propose(tools, "consumables_reorder", sneaky)

    assert proposed["status"] == "awaiting_confirmation"
    assert "total 1,800 rupees" in proposed["readback"]
    assert "delivery and taxes are to be quoted" in proposed["readback"]
    (card,) = of_type(events, "confirm")
    assert card["kind"] == "consumables_reorder" and card["details"]["chargeable_inr"] == 1800

    assert (await execute(tools, proposed["plan_id"]))["status"] == "not_confirmed"
    tools.confirmations.press(tools.confirmations.pending.id, accept=True)
    done = await execute(tools, proposed["plan_id"])

    assert done["status"] == "done" and "ORD-0001" in done["say"]
    order = await tools.dispatch("get_status", {"ref": "ORD-0001"})
    assert (order["kind"], order["status"]) == ("order", "placed")
    steps = [(e["step"], e["status"]) for e in of_type(events, "plan_step")]
    assert steps[-1] == ("notify_clinic", "done") and ("create_order", "done") in steps


async def test_changing_the_items_after_the_yes_needs_a_new_yes(tickets, events):
    tools = make(tickets, events)
    plan_id = (await propose(tools, "consumables_reorder", ORDER))["plan_id"]
    agree(tools)  # yes to four packs...

    more = [{"part_number": "EL-50", "qty": 40}]
    changed = await propose(tools, "consumables_reorder", {"items": more}, plan_id=plan_id)
    result = await execute(tools, plan_id)  # ...is not a yes to forty

    assert "total 18,000 rupees" in changed["readback"]
    assert result["status"] == "not_confirmed"
    assert (await tools.dispatch("get_status", {"ref": "ORD-0001"}))["status"] == "not_found"
