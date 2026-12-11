"""Mock operations systems: the asset register, stock, engineer diary, courier and outbox.

These stand in for the real systems a service desk would call. They are mocks, but they
keep the promises a real one must: a part unit or an engineer slot can be held by only one
caller, however many try at once, and every hold can be released again (which is what the
workflow engine does when a later step fails).

All records live in the `DocStore`, so they persist the same way on SQLite and Firestore.

Two things here happen later than the request that caused them, and both are driven by an
injected clock so tests can move time:

- a part held for an engineer visit goes back into stock when its hold runs out
  (`expire_holds`);
- a queued message is sent by `send_pending`, which a worker calls (see worker.py).

Every device, clinic, engineer and stock figure at the bottom of this file is invented.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

from pydantic import BaseModel

from voice_agent.clock import LOCAL_TIME
from voice_agent.workflows.docstore import DocStore, create_numbered
from voice_agent.workflows.entitlement import Asset
from voice_agent.workflows.slots import VisitWindow

logger = logging.getLogger(__name__)

ASSETS, CLINICS, STOCK = "assets", "clinics", "stock"
UNIT_HOLDS, RESERVATIONS = "unit_holds", "reservations"
SLOT_CLAIMS, VISITS, OUTBOX = "slot_claims", "visits", "outbox"
RMAS, PICKUPS, PICKUP_CLAIMS, ORDERS = "rmas", "pickups", "pickup_claims", "orders"
HOLD_EXPIRIES, SEND_CLAIMS, META = "hold_expiries", "send_claims", "meta"

# A part reserved for an engineer visit is held this long, then goes back into stock. An
# engine setting from the workflow design, not a figure from the knowledge base.
HOLD_HOURS = 72
# Sending a queued message: how many tries it gets, the wait before the second try (it
# doubles each time), and how long a try may run before another worker may take it over.
SEND_MAX_ATTEMPTS = 5
SEND_RETRY_SECONDS = 60
SEND_CLAIM_SECONDS = 300
# Bump when the demo data below gains rows, so stores seeded earlier get the new rows.
SEED_VERSION = 2
# The mock courier collects this many parcels per region in each half of a working day.
PICKUPS_PER_HALF_DAY = 2
# The two visit windows of a working day, written the way they are spoken.
HALVES = {"morning": "10 to 12", "afternoon": "2 to 4"}
# How far ahead the diary is searched when no response time is promised. An engine
# setting, not a promise to the customer.
DEFAULT_HORIZON_DAYS = 7

# A message handed to a `Sender` has left the server; raising means it did not.
Sender = Callable[[dict[str, Any]], None]


def demo_sender(message: dict[str, Any]) -> None:
    """Stands in for an SMS gateway. Nothing leaves the server: the row is only marked sent."""
    logger.info("demo outbox: %s, nothing was really sent", message.get("template"))


class Clinic(BaseModel):
    id: str
    name: str
    phone: str
    region: str
    address: str = ""


class Slot(BaseModel):
    id: str
    engineer: str
    day: date
    half: str

    @property
    def spoken(self) -> str:
        return f"{self.day:%A} {self.day.day} {self.day:%B} {self.half}, {HALVES[self.half]}"


class OpsBackends:
    def __init__(
        self,
        store: DocStore,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        on_hold_expired: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._store = store
        self._clock = clock
        # Told about each hold released because it ran out, wherever that is noticed.
        self._on_hold_expired = on_hold_expired
        self._seeded = False

    # -- asset register ----------------------------------------------------

    def asset(self, serial: str, *, on: date | None = None) -> Asset | None:
        """The device's record. `on` is the day it is judged on (default today): the
        recent demo devices' dates follow that day, see `_keep_recent`."""
        self._seed()
        fields = self._store.get(ASSETS, serial)
        if not fields:
            return None
        if serial in RECENT_DEMO_SERIALS:
            fields = _keep_recent(fields, on or self._clock().astimezone(LOCAL_TIME).date())
        return Asset.model_validate(fields)

    def serials(self) -> list[str]:
        self._seed()
        return [serial for serial, _ in self._store.list(ASSETS)]

    def clinic(self, clinic_id: str) -> Clinic | None:
        self._seed()
        fields = self._store.get(CLINICS, clinic_id)
        return Clinic.model_validate(fields) if fields else None

    def clinics(self) -> list[Clinic]:
        self._seed()
        return [Clinic.model_validate(fields) for _, fields in self._store.list(CLINICS)]

    # -- parts -------------------------------------------------------------

    def reserve_part(
        self,
        part: str,
        ref: str,
        *,
        near: str,
        qty: int = 1,
        hold_hours: int | None = HOLD_HOURS,
        plan_id: str | None = None,
    ) -> dict[str, Any]:
        """Hold `qty` units of a part for a ticket, return or order, nearest depot first.

        Each unit in stock is a numbered hold document; `create` on it succeeds for exactly
        one caller, so stock cannot be promised twice. All the units come from one depot.
        With no depot able to supply them the reservation is recorded as a backorder.

        `hold_hours` is how long the hold lasts before `expire_holds` releases it. None
        means an allocation that does not run out (an order, a replacement device).
        """
        self._seed()
        self.expire_holds()  # stock whose hold has run out is free for this caller
        depots = [
            (fields["depot"], int(fields["on_hand"]))
            for _, fields in self._store.list(STOCK)
            if fields["part"] == part
        ]
        depots.sort(key=lambda item: item[0] != near)  # the clinic's own depot first
        record: dict[str, Any] = {
            "part": part,
            "qty": qty,
            "for": ref,
            "ticket_id": ref if ref.startswith("TKT-") else None,
            "plan_id": plan_id,
            "depot": None,
            "unit": None,
            "units": [],
            "status": "backorder",
            "created_at": self._clock().isoformat(),
        }
        for depot, on_hand in depots:
            units = self._hold_units(part, depot, on_hand, ref, qty)
            if units:
                record.update(status="held", depot=depot, unit=units[0], units=units)
                if hold_hours is not None:
                    expires = self._clock() + timedelta(hours=hold_hours)
                    record["expires_at"] = expires.isoformat()
                break
        record["id"] = create_numbered(self._store, RESERVATIONS, "RSV", record)
        return record

    def _hold_units(self, part: str, depot: str, on_hand: int, ref: str, qty: int) -> list[str]:
        """Hold `qty` units at one depot, or none of them."""
        held: list[str] = []
        for number in range(1, on_hand + 1):
            unit = f"{part}_{depot}_{number}"
            if self._store.create(UNIT_HOLDS, unit, {"for": ref}):
                held.append(unit)
                if len(held) == qty:
                    return held
        for unit in held:  # not enough here: give back what was taken
            self._store.delete(UNIT_HOLDS, unit)
        return []

    def free_units(self, part: str) -> dict[str, int]:
        """Depot to the number of units of the part that nobody holds. Read-only."""
        self._seed()
        held = [unit for unit, _ in self._store.list(UNIT_HOLDS)]
        free: dict[str, int] = {}
        for _, fields in self._store.list(STOCK):
            if fields["part"] == part:
                prefix = f"{part}_{fields['depot']}_"
                taken = sum(1 for unit in held if unit.startswith(prefix))
                free[fields["depot"]] = max(0, int(fields["on_hand"]) - taken)
        return free

    def release_reservation(self, reservation_id: str, *, status: str = "released") -> None:
        record = self._store.get(RESERVATIONS, reservation_id)
        if record is None or record["status"] not in ("held", "backorder"):
            return
        for unit in record.get("units") or ([record["unit"]] if record.get("unit") else []):
            self._store.delete(UNIT_HOLDS, unit)
        self._store.put(RESERVATIONS, reservation_id, {**record, "status": status})

    def expire_holds(self) -> list[dict[str, Any]]:
        """Release every held reservation whose hold has run out. Returns those released.

        Each expiry is claimed with `create` first, so when two workers sweep at once only
        one of them frees the units. Without that, the slower one could delete a hold that
        a new reservation had just taken on the same unit.
        """
        now = self._clock()
        expired: list[dict[str, Any]] = []
        for reservation_id, record in self._store.list(RESERVATIONS):
            if not hold_has_run_out(record, now):
                continue
            if not self._store.create(HOLD_EXPIRIES, reservation_id, {"at": now.isoformat()}):
                continue
            self.release_reservation(reservation_id, status="expired")
            expired.append({**record, "id": reservation_id, "status": "expired"})
            if self._on_hold_expired is not None:
                self._on_hold_expired(expired[-1])
        return expired

    # -- engineer diary ----------------------------------------------------

    def free_slots(
        self, region: str, *, today: date, deadline: date, wanted: VisitWindow | None = None
    ) -> list[Slot]:
        """Free visit slots in a region, soonest first, up to and including `deadline`.

        The diary is not stored: every engineer has a morning and an afternoon slot each
        working day (Monday to Saturday), and a slot is taken if a claim document exists
        for it. If the user's preferred day or half-day has a free slot, those come first.
        """
        self._seed()
        engineers = [
            name for name, fields in self._store.list("engineers") if fields["region"] == region
        ]
        slots: list[Slot] = []
        day = today + timedelta(days=1)  # nobody is dispatched for the same day
        while day <= deadline:
            if day.weekday() != 6:  # Sunday
                for half in HALVES:
                    for engineer in engineers:
                        slot_id = f"{engineer}_{day.isoformat()}_{half}"
                        if self._store.get(SLOT_CLAIMS, slot_id) is None:
                            slots.append(Slot(id=slot_id, engineer=engineer, day=day, half=half))
            day += timedelta(days=1)
        return _preferred_first(slots, wanted)

    def book_visit(self, ticket_id: str, candidates: list[Slot]) -> dict[str, Any] | None:
        """Claim the first candidate slot still free. None if every one has been taken."""
        for slot in candidates:
            if self._store.create(SLOT_CLAIMS, slot.id, {"ticket_id": ticket_id}):
                record = {
                    "ticket_id": ticket_id,
                    "slot_id": slot.id,
                    "engineer": slot.engineer,
                    "window": slot.spoken,
                    "status": "booked",
                }
                record["id"] = create_numbered(self._store, VISITS, "VIS", record)
                return record
        return None

    def cancel_visit(self, visit_id: str) -> None:
        record = self._store.get(VISITS, visit_id)
        if record is None or record["status"] == "cancelled":
            return
        self._store.delete(SLOT_CLAIMS, record["slot_id"])  # the slot is free again
        self._store.put(VISITS, visit_id, {**record, "status": "cancelled"})

    # -- returns: the RMA record and the courier pickup ---------------------

    def create_rma(self, fields: dict[str, Any]) -> dict[str, Any]:
        record = {**fields, "status": "open", "created_at": self._clock().isoformat()}
        record["id"] = create_numbered(self._store, RMAS, "RMA", record)
        return record

    def open_rma(self, serial: str) -> dict[str, Any] | None:
        """The return already open for this device, if there is one."""
        for rma_id, record in self._store.list(RMAS):
            if record.get("serial") == serial and record.get("status") == "open":
                return {**record, "id": rma_id}
        return None

    def void_rma(self, rma_id: str) -> None:
        record = self._store.get(RMAS, rma_id)
        if record is not None and record["status"] != "void":
            self._store.put(RMAS, rma_id, {**record, "status": "void"})  # kept, never deleted

    def free_pickups(
        self, region: str, *, today: date, wanted: VisitWindow | None = None
    ) -> list[Slot]:
        """Free courier pickups in a region for the coming week, soonest first.

        As with the engineer diary, only the claims are stored.
        """
        slots: list[Slot] = []
        day = today + timedelta(days=1)
        while day <= today + timedelta(days=DEFAULT_HORIZON_DAYS):
            if day.weekday() != 6:  # Sunday
                for half in HALVES:
                    for number in range(1, PICKUPS_PER_HALF_DAY + 1):
                        slot_id = f"{region}_{day.isoformat()}_{half}_{number}"
                        if self._store.get(PICKUP_CLAIMS, slot_id) is None:
                            slots.append(Slot(id=slot_id, engineer="courier", day=day, half=half))
            day += timedelta(days=1)
        return _preferred_first(slots, wanted)

    def schedule_pickup(self, rma_id: str, candidates: list[Slot]) -> dict[str, Any] | None:
        """Claim the first candidate pickup still free. None if every one has been taken."""
        for slot in candidates:
            if self._store.create(PICKUP_CLAIMS, slot.id, {"rma_id": rma_id}):
                record = {
                    "rma_id": rma_id,
                    "slot_id": slot.id,
                    "window": slot.spoken,
                    "status": "booked",
                }
                record["id"] = create_numbered(self._store, PICKUPS, "PCK", record)
                return record
        return None

    def cancel_pickup(self, pickup_id: str) -> None:
        record = self._store.get(PICKUPS, pickup_id)
        if record is None or record["status"] == "cancelled":
            return
        self._store.delete(PICKUP_CLAIMS, record["slot_id"])
        self._store.put(PICKUPS, pickup_id, {**record, "status": "cancelled"})

    # -- orders ------------------------------------------------------------

    def create_order(
        self, clinic: Clinic, lines: list[dict[str, Any]], *, address: str, plan_id: str
    ) -> dict[str, Any]:
        """Place an order and allocate its stock, line by line.

        A line that no depot can supply in full goes on backorder; the order still stands.
        Prices arrive already worked out from the knowledge base: this only stores them.
        """
        self._seed()
        order: dict[str, Any] = {
            "clinic_id": clinic.id,
            "clinic": clinic.name,
            "delivery_address": address,
            "plan_id": plan_id,
            "lines": [],
            "total_inr": sum(line["line_inr"] for line in lines),
            "status": "placed",
            "created_at": self._clock().isoformat(),
        }
        order["id"] = create_numbered(self._store, ORDERS, "ORD", order)
        for line in lines:
            held = self.reserve_part(
                line["part"],
                order["id"],
                near=clinic.region,
                qty=line["qty"],
                hold_hours=None,
                plan_id=plan_id,
            )
            status = "allocated" if held["status"] == "held" else "backorder"
            order["lines"].append(
                {**line, "status": status, "depot": held["depot"], "reservation": held["id"]}
            )
        self._store.put(ORDERS, order["id"], order)
        return order

    def cancel_order(self, order_id: str) -> None:
        record = self._store.get(ORDERS, order_id)
        if record is None or record["status"] == "cancelled":
            return
        for line in record.get("lines", []):
            self.release_reservation(line["reservation"])
        self._store.put(ORDERS, order_id, {**record, "status": "cancelled"})

    # -- outbox ------------------------------------------------------------

    def queue_message(
        self, to: str, template: str, payload: dict[str, Any], *, plan_id: str | None = None
    ) -> dict[str, Any]:
        """Queue an SMS to the clinic. Nothing is sent here: `send_pending` does that."""
        record = {
            "channel": "sms",
            "to": to,
            "template": template,
            "payload": payload,
            "plan_id": plan_id,
            "status": "queued",
            "attempts": 0,
            "created_at": self._clock().isoformat(),
        }
        record["id"] = create_numbered(self._store, OUTBOX, "NTF", record)
        return record

    def send_pending(self, send: Sender = demo_sender, *, limit: int = 50) -> list[dict[str, Any]]:
        """Try to send the queued messages that are due. Returns the rows it changed.

        A try is made by whoever wins the `create` of its claim, so two workers never make
        the same try twice. A failed try leaves the row queued with a later
        `next_attempt_at`; after SEND_MAX_ATTEMPTS the row is marked "failed" for a person
        to look at. A worker that dies mid-try leaves its claim behind; once that claim is
        older than SEND_CLAIM_SECONDS the try counts as failed and the next one is free.
        Such a message can therefore be delivered twice, but it is never lost.
        """
        now = self._clock()
        changed: list[dict[str, Any]] = []
        for message_id, row in self._store.list(OUTBOX):
            if len(changed) >= limit:
                break
            if row.get("status") != "queued":
                continue
            due = row.get("next_attempt_at")
            if due and datetime.fromisoformat(due) > now:
                continue
            attempt = int(row.get("attempts", 0)) + 1
            claim_id = f"{message_id}-{attempt}"
            error: str | None = None
            if self._store.create(SEND_CLAIMS, claim_id, {"at": now.isoformat()}):
                try:
                    send({**row, "id": message_id})
                except Exception:
                    # The detail can name a gateway or a phone number: it stays in the log.
                    logger.exception("could not send %s", message_id)
                    error = "the gateway refused it or could not be reached"
            else:
                claim = self._store.get(SEND_CLAIMS, claim_id)
                stale = now - timedelta(seconds=SEND_CLAIM_SECONDS)
                if claim is None or datetime.fromisoformat(claim["at"]) > stale:
                    continue  # another worker is sending it right now
                error = "an earlier try did not finish"
            row = {**row, "attempts": attempt}
            if error is None:
                row.update(status="sent", sent_at=now.isoformat(), sent_via=_via(send))
                row.pop("next_attempt_at", None)
                row.pop("last_error", None)
            elif attempt >= SEND_MAX_ATTEMPTS:
                row.update(status="failed", last_error=error)
                row.pop("next_attempt_at", None)
            else:
                wait = SEND_RETRY_SECONDS * 2 ** (attempt - 1)
                row.update(
                    last_error=error, next_attempt_at=(now + timedelta(seconds=wait)).isoformat()
                )
            self._store.put(OUTBOX, message_id, row)
            changed.append({**row, "id": message_id})
        return changed

    def outbox(self) -> list[dict[str, Any]]:
        """Every outbox row, oldest first. Read-only."""
        return [{**row, "id": message_id} for message_id, row in self._store.list(OUTBOX)]

    # -- lookups -----------------------------------------------------------

    def record(self, ref: str) -> tuple[str, dict[str, Any]] | None:
        """(kind, record) for a reservation, visit, message, return, pickup or order id.

        A reservation whose hold has run out reads as "expired" even before a sweep has
        released it.
        """
        kind = _KINDS.get(ref.partition("-")[0])
        fields = self._store.get(kind[1], ref) if kind else None
        if not kind or not fields:
            return None
        if kind[0] == "reservation" and hold_has_run_out(fields, self._clock()):
            fields = {**fields, "status": "expired"}
        return kind[0], fields

    # -- demo data ---------------------------------------------------------

    def _seed(self) -> None:
        """Load the demo register the first time it is needed, if the store lacks it.

        Done lazily so that starting the app never writes to Firestore, and with `create`
        so that two instances seeding at once end with one copy. `create` never
        overwrites, so a store seeded by an earlier version only gains the rows it lacks.
        """
        if self._seeded:
            return
        self._seeded = True
        if (self._store.get(META, "seed") or {}).get("version") == SEED_VERSION:
            return
        for asset in DEMO_ASSETS:
            self._store.create(ASSETS, asset["serial"], asset)
        for clinic in DEMO_CLINICS:
            self._store.create(CLINICS, clinic["id"], clinic)
        for part, depot, on_hand in DEMO_STOCK:
            fields = {"part": part, "depot": depot, "on_hand": on_hand}
            self._store.create(STOCK, f"{part}_{depot}", fields)
        for engineer, region in DEMO_ENGINEERS:
            self._store.create("engineers", engineer, {"region": region})
        self._store.put(META, "seed", {"version": SEED_VERSION})


_KINDS = {
    "RSV": ("reservation", RESERVATIONS),
    "VIS": ("visit", VISITS),
    "NTF": ("message", OUTBOX),
    "RMA": ("return", RMAS),
    "PCK": ("pickup", PICKUPS),
    "ORD": ("order", ORDERS),
}


def hold_has_run_out(record: dict[str, Any], now: datetime) -> bool:
    return (
        record.get("status") == "held"
        and bool(record.get("expires_at"))
        and datetime.fromisoformat(record["expires_at"]) <= now
    )


def _preferred_first(slots: list[Slot], wanted: VisitWindow | None) -> list[Slot]:
    if wanted is not None:
        slots.sort(
            key=lambda slot: (
                wanted.day is not None and slot.day != wanted.day,
                wanted.half is not None and slot.half != wanted.half,
            )
        )
    return slots


def _via(send: Sender) -> str:
    return "demo (nothing left the server)" if send is demo_sender else "gateway"


# INVENTED DEMO DATA. Every clinic, address, phone number, device, engineer and stock
# figure below is made up for the demo; none is a real customer or a real stock count.
# Dates are chosen so the register holds one device of each kind: in warranty, battery-only
# expired, on each plan year, out of everything, beyond the free travel radius, in a region
# with no engineer, and (for returns) delivered a few days before the demo date of
# 6 December 2026, with and without a subsidy.
DEMO_CLINICS: list[dict[str, Any]] = [
    {
        "id": "CLN-001",
        "name": "Sharma Clinic",
        "phone": "+91-00000-00101",
        "region": "hubli",
        "address": "Demo Street 1, Hubli (invented)",
    },
    {
        "id": "CLN-002",
        "name": "Asha Nursing Home",
        "phone": "+91-00000-00102",
        "region": "blr",
        "address": "Demo Street 2, Bengaluru (invented)",
    },
    {
        "id": "CLN-003",
        "name": "Gadag Rural Clinic",
        "phone": "+91-00000-00103",
        "region": "gadag",
        "address": "Demo Street 3, Gadag (invented)",
    },
]
# The demo devices for return demos were "just delivered" on DEMO_DAY. On a later day
# their invoice and delivery dates move forward by the same number of days, so a
# dead-on-arrival return can still be shown. Read time, not seed time, because a store
# seeded earlier (Firestore on the live site) keeps the dates it was given.
DEMO_DAY = date(2026, 12, 6)
RECENT_DEMO_SERIALS = frozenset({"P12-700118", "P12-700264"})


def _keep_recent(fields: dict[str, Any], today: date) -> dict[str, Any]:
    shift = today - DEMO_DAY
    if shift.days <= 0:
        return fields
    moved = dict(fields)
    for name in ("invoice_date", "delivery_date"):
        if moved.get(name):
            moved[name] = (date.fromisoformat(str(moved[name])[:10]) + shift).isoformat()
    return moved


DEMO_ASSETS: list[dict[str, Any]] = [
    {
        "serial": "P12-483901",
        "model": "pulsekit-p12",
        "clinic_id": "CLN-001",
        "invoice_date": "2025-03-14",
        "delivery_date": "2025-03-17",
        "plan": "plus",
        "plan_start": "2026-02-01",
        "distance_km": 32,
    },
    {
        "serial": "P12-483915",
        "model": "pulsekit-p12",
        "clinic_id": "CLN-001",
        "invoice_date": "2026-06-10",
        "delivery_date": "2026-06-12",
        "distance_km": 32,
    },
    {
        "serial": "P12-520044",
        "model": "pulsekit-p12",
        "clinic_id": "CLN-002",
        "invoice_date": "2025-06-20",
        "delivery_date": "2025-06-23",
        "plan": "plus",
        "plan_start": "2026-11-10",
        "distance_km": 12,
        "metro": True,
    },
    {
        "serial": "P12-610233",
        "model": "pulsekit-p12",
        "clinic_id": "CLN-003",
        "invoice_date": "2024-01-20",
        "delivery_date": "2024-01-24",
        "subsidy": True,
        "distance_km": 74,
    },
    {
        "serial": "P12-700118",
        "model": "pulsekit-p12",
        "clinic_id": "CLN-001",
        "invoice_date": "2026-11-30",
        "delivery_date": "2026-12-03",
        "distance_km": 32,
    },
    {
        "serial": "P12-700264",
        "model": "pulsekit-p12",
        "clinic_id": "CLN-003",
        "invoice_date": "2026-11-28",
        "delivery_date": "2026-12-02",
        "subsidy": True,
        "distance_km": 74,
    },
    {
        "serial": "CP3-100245",
        "model": "cardiora-pulse-3",
        "clinic_id": "CLN-002",
        "invoice_date": "2026-09-12",
        "delivery_date": "2026-09-15",
        "distance_km": 12,
        "metro": True,
    },
    {
        "serial": "CP3-100388",
        "model": "cardiora-pulse-3",
        "clinic_id": "CLN-002",
        "invoice_date": "2026-11-20",
        "delivery_date": "2026-11-22",
        "distance_km": 12,
        "metro": True,
    },
]
DEMO_STOCK = [
    ("BP-52", "hubli", 2),
    ("BP-52", "blr", 5),
    ("PC-10", "hubli", 0),
    ("PC-10", "blr", 3),
    ("EL-50", "hubli", 12),
    ("EL-50", "blr", 40),
    ("ES-06", "blr", 4),
    ("TP-80", "hubli", 30),
    ("TP-80", "blr", 60),
    ("DA-18M", "blr", 3),
    ("CC-01", "hubli", 0),
    ("CC-01", "blr", 2),
    # Whole devices, for dead-on-arrival replacements. Stocked under the product id.
    ("pulsekit-p12", "blr", 2),
]
DEMO_ENGINEERS = [("eng-ravi", "hubli"), ("eng-meena", "blr"), ("eng-arun", "blr")]
