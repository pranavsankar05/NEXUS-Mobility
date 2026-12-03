"""Messages for the NEXUS-Mobility Contract Net protocol (spec section 5). Pure Python, no Mesa.

Six message types, all frozen dataclasses. Every message has the simulation minute it was
sent at, a sender and a receiver (agent names). Mesa agents will send these in M3.

  CFP         the Commuter asks for an offer from origin to destination
  Bid         an agent offers edges, minutes and a fare range for a CFP
  Decline     an agent cannot or will not bid, with a reason
  Counter     the Commuter asks for a lower fare or a shorter time (at most one round;
              only agents that can concede answer it)
  Award       the Commuter accepts a bid
  Disruption  something changed (delay, closure, surge, rain, traffic)

The field sets are ASSUMPTIONS made without the spec text in front of me. Adjust them in
one place, here, if the spec needs more.

MessageLog keeps messages in order and writes logs/messages.csv with the columns in
LOG_COLUMNS. The detail column holds the other fields as JSON.
"""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, Dict, List, Optional, Tuple

DISRUPTION_CAUSES = ("delay", "closure", "surge", "rain", "traffic")
LOG_COLUMNS = ("seq", "minute", "kind", "sender", "receiver", "cfp_id", "detail")
_COMMON_FIELDS = ("minute", "sender", "receiver", "cfp_id")


def _need_text(value: str, name: str) -> None:
    if not value:
        raise ValueError(f"{name} must not be empty")


def _need_non_negative(value: Optional[float], name: str) -> None:
    if value is not None and value < 0:
        raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True, kw_only=True)
class Message:
    kind: ClassVar[str] = "message"
    minute: float
    sender: str
    receiver: str

    def __post_init__(self) -> None:
        _need_non_negative(self.minute, "minute")
        _need_text(self.sender, "sender")
        _need_text(self.receiver, "receiver")


@dataclass(frozen=True, kw_only=True)
class CFP(Message):
    kind: ClassVar[str] = "CFP"
    cfp_id: str
    origin: str
    destination: str
    depart_min: float  # minutes after midnight
    max_fare: Optional[float] = None  # rupees
    max_minutes: Optional[float] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _need_text(self.cfp_id, "cfp_id")
        _need_text(self.origin, "origin")
        _need_text(self.destination, "destination")
        _need_non_negative(self.depart_min, "depart_min")
        _need_non_negative(self.max_fare, "max_fare")
        _need_non_negative(self.max_minutes, "max_minutes")


@dataclass(frozen=True, kw_only=True)
class Bid(Message):
    kind: ClassVar[str] = "Bid"
    cfp_id: str
    edge_ids: Tuple[str, ...]
    minutes: float
    fare_low: float  # rupees
    fare_high: float
    estimated: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        _need_text(self.cfp_id, "cfp_id")
        if not self.edge_ids:
            raise ValueError("a bid needs at least one edge")
        _need_non_negative(self.minutes, "minutes")
        _need_non_negative(self.fare_low, "fare_low")
        if self.fare_high < self.fare_low:
            raise ValueError("fare_high must be >= fare_low")


@dataclass(frozen=True, kw_only=True)
class Decline(Message):
    kind: ClassVar[str] = "Decline"
    cfp_id: str
    reason: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _need_text(self.cfp_id, "cfp_id")
        _need_text(self.reason, "reason")


@dataclass(frozen=True, kw_only=True)
class Counter(Message):
    kind: ClassVar[str] = "Counter"
    cfp_id: str
    max_fare: Optional[float] = None
    max_minutes: Optional[float] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _need_text(self.cfp_id, "cfp_id")
        if self.max_fare is None and self.max_minutes is None:
            raise ValueError("a counter must ask for a lower fare or a shorter time")
        _need_non_negative(self.max_fare, "max_fare")
        _need_non_negative(self.max_minutes, "max_minutes")


@dataclass(frozen=True, kw_only=True)
class Award(Message):
    kind: ClassVar[str] = "Award"
    cfp_id: str
    edge_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        _need_text(self.cfp_id, "cfp_id")
        if not self.edge_ids:
            raise ValueError("an award needs at least one edge")


@dataclass(frozen=True, kw_only=True)
class Disruption(Message):
    kind: ClassVar[str] = "Disruption"
    cause: str
    target: str  # an edge id, a route id or a mode
    delay_min: float = 0.0
    until_min: Optional[float] = None  # minute the disruption ends, None = unknown
    value: Optional[float] = None  # rain severity or surge multiplier, when applicable

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cause not in DISRUPTION_CAUSES:
            raise ValueError(f"cause must be one of {DISRUPTION_CAUSES}")
        _need_text(self.target, "target")
        _need_non_negative(self.delay_min, "delay_min")
        if self.until_min is not None and self.until_min < self.minute:
            raise ValueError("until_min must not be before minute")
        _need_non_negative(self.value, "value")


class MessageLog:
    """Messages in the order they were sent."""

    def __init__(self) -> None:
        self._messages: List[Message] = []

    def append(self, message: Message) -> None:
        if not isinstance(message, Message):
            raise TypeError("only Message objects can be logged")
        self._messages.append(message)

    def __len__(self) -> int:
        return len(self._messages)

    def messages(self) -> List[Message]:
        return list(self._messages)

    def of_kind(self, kind: str) -> List[Message]:
        return [m for m in self._messages if m.kind == kind]

    def counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for message in self._messages:
            counts[message.kind] = counts.get(message.kind, 0) + 1
        return counts

    def rows(self) -> List[Dict[str, object]]:
        rows = []
        for seq, message in enumerate(self._messages, start=1):
            fields = asdict(message)
            detail = {k: v for k, v in fields.items() if k not in _COMMON_FIELDS}
            rows.append(
                {
                    "seq": seq,
                    "minute": message.minute,
                    "kind": message.kind,
                    "sender": message.sender,
                    "receiver": message.receiver,
                    "cfp_id": fields.get("cfp_id", ""),
                    "detail": json.dumps(detail, sort_keys=True, separators=(",", ":")),
                }
            )
        return rows

    def write_csv(self, path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows())
