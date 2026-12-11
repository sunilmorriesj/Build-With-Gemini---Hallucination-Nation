"""The `rma` workflow: send a device back for a replacement or a refund.

Whether a device may come back, and for what, is decided by `entitlement.check_return`
from the return policy's facts and the delivery date on the asset register. The model
supplies only the serial, the reason and what the customer says about the box; it cannot
supply a delivery date, a decision or an amount.

Steps: check the return rules, raise a ticket, open the return (RMA), reserve a
replacement device (replacements only), book the courier pickup, message the clinic.

What the knowledge base does not give is not made up:

- The refund amount. The register does not hold what the customer paid, so the plan says
  the amount is "to be quoted" and states only the restocking fee percentage, which the
  policy does give.
- A replacement for a device that fails after the dead-on-arrival window. The policy has
  no such rule, so the request is refused with the reason and the agent can offer an
  engineer visit instead.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from voice_agent.contracts import Priority, TicketCreate
from voice_agent.workflows.backends import Slot
from voice_agent.workflows.entitlement import RETURN_REASONS, ReturnDecision, check_return
from voice_agent.workflows.registry import (
    READBACK_MAX_WORDS,
    READBACK_ROOM_FOR_APPROVAL,
    SAY_MAX_WORDS,
    SUPPORT_PHONE,
    Deps,
    PlannedStep,
    Prepared,
    StepContext,
    StepDef,
    StepFailed,
    StepResult,
    Workflow,
    cancel_ticket,
    check_window,
    first_that_fits,
    invalid,
    limit_words,
    missing,
    registered_asset,
)
from voice_agent.workflows.slots import parse_window, say_grouped

REPLACE, REFUND = "replace", "refund"
# Returns have no response time in the knowledge base, so the ticket takes the middle
# priority. An engine default, not a promise to the customer.
TICKET_PRIORITY = Priority.MEDIUM

_REASON_WORDS = {
    "doa": ("doa", "arrival", "deliver"),
    "faulty": ("fault", "defect", "broken", "notworking", "stopped"),
    "unwanted": ("unwanted", "refund", "return", "notneeded", "changedmind"),
}


def read_reason(heard: str) -> str | None:
    """ "dead on arrival", "DOA" and "doa" all give "doa"; None if no reason is recognised."""
    text = "".join(ch for ch in heard.casefold() if ch.isalnum())
    for reason, words in _REASON_WORDS.items():
        if text == reason or any(word in text for word in words):
            return reason
    return None


def read_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().casefold()
    return True if text in ("true", "yes") else False if text in ("false", "no") else None


def _pickups(slots: dict[str, Any], deps: Deps, today: date) -> list[Slot]:
    wanted = (
        parse_window(slots["pickup_window"], today=today) if slots.get("pickup_window") else None
    )
    return deps.ops.free_pickups(slots["_region"], today=today, wanted=wanted)


def _prepare_rma(raw: dict[str, Any], deps: Deps, today: date, session_id: str | None) -> Prepared:
    out = Prepared(slots={})
    slots = out.slots
    asset = registered_asset(raw, deps, out, "What is the serial number of the device?")

    if raw.get("reason"):
        reason = read_reason(str(raw["reason"]))
        if reason is None:
            out.invalid.append(invalid("reason", raw["reason"], list(RETURN_REASONS), codes=False))
        else:
            slots["reason"] = reason
    else:
        out.missing.append(
            missing(
                "reason",
                "Why is the device coming back: it did not work on delivery, it has "
                "developed a fault, or the customer does not want it?",
            )
        )
    for name in ("box_and_accessories_kept", "sealed_box"):
        if name in raw and (answer := read_bool(raw[name])) is not None:
            slots[name] = answer
    check_window(raw, "pickup_window", out, today)
    if asset is None or "reason" not in slots or not out.ready:
        return out
    if already := deps.ops.open_rma(asset.serial):
        out.refused = [f"a return is already open for this device: {already['id']}"]
        return out

    decision = check_return(
        asset,
        deps.facts,
        reason=slots["reason"],
        today=today,
        box_kept=slots.get("box_and_accessories_kept"),
        sealed=slots.get("sealed_box"),
    )
    out.eligibility = decision.model_dump(mode="json", exclude={"sources"})
    out.sources = list(decision.sources)
    if decision.refused:
        out.refused = decision.reasons
        return out
    if decision.needs == "box_and_accessories_kept":
        ask = "Does the customer still have the original box and all the accessories?"
        out.missing.append(missing("box_and_accessories_kept", ask))
        return out
    if decision.needs == "sealed_box":
        out.missing.append(
            missing("sealed_box", "Is the device unused and still in its sealed box?")
        )
        return out

    clinic = deps.ops.clinic(asset.clinic_id)
    if clinic is None:
        raise StepFailed(f"no clinic is on record for {asset.serial}")
    # Only the answer that this decision rests on is kept, so a stray answer to the other
    # question cannot change the plan's hash.
    unused = "sealed_box" if decision.decision == REPLACE else "box_and_accessories_kept"
    slots.pop(unused, None)
    slots.update(
        _clinic=clinic.name,
        _phone=clinic.phone,
        _region=clinic.region,
        _model=asset.model,
        _decision=decision.decision,
        _fee_percent=decision.restocking_fee_percent,
        _dispatch_days=decision.dispatch_working_days,
        _refund_days=decision.refund_working_days,
        _reasons=decision.reasons,
        # Eligibility is judged on the day the request is made. A plan that waits for
        # approval is not refused because the window closed while it waited.
        _as_of=today.isoformat(),
    )
    free = _pickups(slots, deps, today)
    out.steps = _steps(slots, free)
    out.readback = _readback(slots, free)
    out.card = _card(slots, out, free, decision)
    return out


def _terms(slots: dict[str, Any]) -> str:
    """What the customer gets, in a few words. The refund amount is never stated."""
    if slots["_decision"] == REPLACE:
        return "replaced free"
    if slots["_fee_percent"]:
        return f"refund less {slots['_fee_percent']} percent restocking fee, amount to be quoted"
    return "full refund, amount to be quoted"


def _pickup_phrase(free: list[Slot]) -> str:
    return (
        f"book pickup for {free[0].spoken}"
        if free
        else "ask the service desk to arrange the pickup, as no courier slot is free"
    )


def _steps(slots: dict[str, Any], free: list[Slot]) -> list[PlannedStep]:
    replace = slots["_decision"] == REPLACE
    steps = [
        PlannedStep(name="check_entitlement", summary="check the return rules"),
        PlannedStep(
            name="create_ticket", summary=f"raise a {TICKET_PRIORITY.value} priority ticket"
        ),
        PlannedStep(
            name="create_rma",
            summary="open the return for a " + ("replacement" if replace else "refund"),
        ),
    ]
    if replace:
        steps.append(PlannedStep(name="reserve_replacement", summary="reserve a replacement"))
    steps.append(PlannedStep(name="schedule_pickup", summary=_pickup_phrase(free)))
    steps.append(PlannedStep(name="notify_clinic", summary="message the clinic"))
    return steps


def _readback(slots: dict[str, Any], free: list[Slot]) -> str:
    replace = slots["_decision"] == REPLACE
    opening = f"For {say_grouped(slots['serial'])} at {slots['_clinic']}:"
    reserve = " reserve a replacement," if replace else ""
    actions = (
        f"I will raise a ticket and the return,{reserve} {_pickup_phrase(free)}, "
        "and message the clinic."
    )
    brief = f"I will open the return,{reserve} {_pickup_phrase(free)}, and message the clinic."
    terms = _terms(slots)
    # A refund can need sign-off, which adds a sentence: leave room for it.
    most = READBACK_MAX_WORDS - (0 if replace else READBACK_ROOM_FOR_APPROVAL)
    return first_that_fits(
        [
            f"{opening} {terms}, {slots['_reasons'][0]}. {actions}",
            f"{opening} {terms}. {actions}",
            f"{opening} {terms}. {brief}",
        ],
        most,
    )


def _card(
    slots: dict[str, Any], out: Prepared, free: list[Slot], decision: ReturnDecision
) -> dict[str, Any]:
    replace = slots["_decision"] == REPLACE
    fields = [
        {"label": "Device", "value": slots["serial"], "say_as": say_grouped(slots["serial"])},
        {"label": "Clinic", "value": slots["_clinic"]},
        {"label": "Reason", "value": slots["reason"]},
        {"label": "Outcome", "value": "Replacement" if replace else "Refund"},
        {"label": "Pickup", "value": free[0].spoken if free else "Service desk to arrange"},
    ]
    if not replace:
        fee = slots["_fee_percent"]
        fields.insert(
            4,
            {
                "label": "Refund",
                "value": "To be quoted"
                + (f", less a {fee} percent restocking fee" if fee else ", in full"),
            },
        )
    return {
        "title": f"{'Replacement' if replace else 'Refund'} for {slots['serial']}",
        "fields": fields,
        "steps": [step.model_dump() for step in out.steps],
        "charges": [],
        "chargeable_inr": 0,
        "amount_to_be_quoted": not replace,
        "reasons": decision.reasons,
        "sources": [source.model_dump() for source in out.sources],
        "readback": out.readback,
    }


def _check_return(ctx: StepContext) -> StepResult:
    """Read-only. Run again at execution so the audit log shows the terms that applied."""
    slots = ctx.slots
    # Judged on the day the return was asked for, also when sign-off came days later.
    asked_on = date.fromisoformat(slots["_as_of"])
    asset = ctx.deps.ops.asset(slots["serial"], on=asked_on)
    if asset is None:
        raise StepFailed(f"{slots['serial']} is no longer on the asset register")
    decision = check_return(
        asset,
        ctx.deps.facts,
        reason=slots["reason"],
        today=asked_on,
        box_kept=slots.get("box_and_accessories_kept"),
        sealed=slots.get("sealed_box"),
    )
    if decision.decision != slots["_decision"]:
        raise StepFailed("the return rules no longer allow this; nothing was done")
    return {
        "detail": _terms(slots),
        "reasons": decision.reasons,
        "kb_sources": [source.cite for source in decision.sources],
    }


def _create_ticket(ctx: StepContext) -> StepResult:
    slots = ctx.slots
    ticket = ctx.deps.tickets.create_ticket(
        TicketCreate(
            summary=f"Return of {slots['serial']} ({slots['reason']}): {slots['_decision']}"[:120],
            description="; ".join(slots["_reasons"]),
            customer=slots["_clinic"],
            priority=TICKET_PRIORITY,
            session_id=ctx.session_id,
            asset_serial=slots["serial"],
            plan_id=ctx.plan_id,
        )
    )
    return {"ref": ticket.id}


def _create_rma(ctx: StepContext) -> StepResult:
    slots = ctx.slots
    if already := ctx.deps.ops.open_rma(slots["serial"]):
        if already.get("plan_id") != ctx.plan_id:
            raise StepFailed(f"a return is already open for this device: {already['id']}")
        return {"ref": already["id"], "detail": _terms(slots)}  # this plan's own, from a retry
    record = ctx.deps.ops.create_rma(
        {
            "serial": slots["serial"],
            "reason": slots["reason"],
            "decision": slots["_decision"],
            "restocking_fee_percent": slots["_fee_percent"],
            "refund_inr": None,  # not on record: quoted by customer care
            "ticket_id": ctx.refs["create_ticket"],
            "plan_id": ctx.plan_id,
        }
    )
    return {"ref": record["id"], "detail": _terms(slots)}


def _reserve_replacement(ctx: StepContext) -> StepResult:
    record = ctx.deps.ops.reserve_part(
        ctx.slots["_model"],
        ctx.refs["create_rma"],
        near=ctx.slots["_region"],
        hold_hours=None,  # an allocation: it must not lapse while the old unit travels
        plan_id=ctx.plan_id,
    )
    if record["status"] == "backorder":
        detail = "no replacement device is in stock, so it is on backorder"
        return {"ref": record["id"], "detail": detail, "degraded": True}
    return {"ref": record["id"], "detail": f"held at the {record['depot']} depot"}


def _schedule_pickup(ctx: StepContext) -> StepResult:
    pickup = ctx.deps.ops.schedule_pickup(
        ctx.refs["create_rma"], _pickups(ctx.slots, ctx.deps, ctx.today)
    )
    if pickup is None:
        raise StepFailed("no courier pickup is free this week")
    return {"ref": pickup["id"], "detail": pickup["window"]}


def _notify_clinic(ctx: StepContext) -> StepResult:
    booked = "schedule_pickup" in ctx.refs
    template = f"return_{ctx.slots['_decision']}" + ("" if booked else "_pickup_to_follow")
    message = ctx.deps.ops.queue_message(
        ctx.slots["_phone"],
        template,
        {"clinic": ctx.slots["_clinic"], **ctx.refs},
        plan_id=ctx.plan_id,
    )
    return {"ref": message["id"]}


def _summarise(slots: dict[str, Any], results: list[dict[str, Any]], status: str) -> str:
    by_step = {result["step"]: result for result in results}
    rma = by_step.get("create_rma", {}).get("ref")
    if status == "failed" or not rma:
        return (
            "I could not complete this, and nothing was booked. "
            f"Please try again or call {SUPPORT_PHONE}."
        )
    said = [f"Return {rma} is open"]
    replacement = by_step.get("reserve_replacement")
    if replacement and replacement["status"] == "done":
        said.append(
            "the replacement is on backorder"
            if replacement.get("degraded")
            else "a replacement is reserved"
        )
    pickup = by_step.get("schedule_pickup", {})
    if pickup.get("status") == "done":
        said.append(f"pickup is booked for {pickup['detail']}")
    else:
        said.append(f"but {pickup.get('detail') or 'the pickup could not be booked'}")
    text = ", ".join(said[:-1]) + (" and " if pickup.get("status") == "done" else ", ")
    text += said[-1] + "."
    if pickup.get("status") != "done":
        text += " The service desk will arrange the pickup."
    if slots["_decision"] == REPLACE and slots.get("_dispatch_days"):
        after = f" The replacement leaves within {slots['_dispatch_days']} working days of pickup."
    elif slots["_decision"] == REFUND and slots.get("_refund_days"):
        after = (
            f" The refund follows within {slots['_refund_days']} working days of the device "
            "reaching the warehouse; the amount will be quoted."
        )
    else:
        after = ""
    return (
        first_that_fits([text + after, text], SAY_MAX_WORDS)
        if after
        else limit_words(text, SAY_MAX_WORDS)
    )


RMA = Workflow(
    name="rma",
    prepare=_prepare_rma,
    steps={
        "check_entitlement": StepDef(_check_return),
        "create_ticket": StepDef(_create_ticket, undo=cancel_ticket),
        "create_rma": StepDef(_create_rma, undo=lambda ctx, ref: ctx.deps.ops.void_rma(ref)),
        "reserve_replacement": StepDef(
            _reserve_replacement,
            critical=False,
            undo=lambda ctx, ref: ctx.deps.ops.release_reservation(ref),
        ),
        "schedule_pickup": StepDef(
            _schedule_pickup,
            critical=False,
            undo=lambda ctx, ref: ctx.deps.ops.cancel_pickup(ref),
        ),
        # The point of no return, so it runs last.
        "notify_clinic": StepDef(_notify_clinic),
    },
    summarise=_summarise,
    slot_names=("serial", "reason", "box_and_accessories_kept", "sealed_box", "pickup_window"),
)
