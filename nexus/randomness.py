"""Independent, reproducible random streams keyed by scenario and event identity."""

import hashlib
import json
import random
from typing import Optional


class RandomStreams:
    """Stateless random draws that do not depend on call order or agent decisions."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)

    def value(self, stream: str, *keys) -> float:
        """Return a stable uniform value for one named stream and event key."""
        payload = json.dumps([self.seed, stream, keys], separators=(",", ":"), default=str)
        digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
        return random.Random(int.from_bytes(digest, "big")).random()

    def scenario_value(self, *keys) -> float:
        """Scenario events use their own stream, independent of service decisions."""
        return self.value("scenario", *keys)

    def execution_value(self, *keys) -> float:
        """Future journey execution noise has a separate deterministic stream."""
        return self.value("execution", *keys)

    def service_outcome(
        self,
        agent_name: str,
        minute: float,
        unavailability_probability: float,
        decline_probability: float,
    ) -> Optional[str]:
        """A stable service disposition for this seed, agent and simulation minute."""
        key = (agent_name, round(float(minute), 6))
        if self.value("availability", *key) < unavailability_probability:
            return "unavailability"
        if self.value("service_decline", *key) < decline_probability:
            return "random decline"
        return None
