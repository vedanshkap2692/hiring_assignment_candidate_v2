"""
Priority Scorer — computes a deterministic retrieval-priority tuple for any container.

The key insight, verified on training data:
  Loading order is FULLY DETERMINISTIC:
    1. departure_time  (ascending — earlier departures loaded first)
    2. port_of_discharge  (alphabetical — PORT_01 < PORT_02 < ... < PORT_18)
    3. weight_class  (HEAVY=0 → MEDIUM=1 → LIGHT=2; HEAVY loads first)

A container with a LOWER priority tuple will be retrieved SOONER.
Therefore: lower-priority containers should sit HIGHER in their stack
(closer to tier 5) so they can be accessed without moving anything above them.

Stack ideal order (bottom → top) = ascending priority (later→sooner departure).
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Tuple

# Weight class retrieval rank: HEAVY retrieved first → lowest rank
WEIGHT_RANK: Dict[str, int] = {
    "HEAVY": 0,
    "MEDIUM": 1,
    "LIGHT": 2,
}

# Sentinel for unknown/missing departure time (placed last — lowest urgency)
_FAR_FUTURE = datetime(2099, 1, 1)

# Priority type: (departure_unix, port_str, weight_rank)
Priority = Tuple[float, str, int]


def parse_dt(dt_str: str) -> datetime:
    """Parse ISO-8601 datetime string, returning far-future on failure."""
    if not dt_str:
        return _FAR_FUTURE
    try:
        return datetime.fromisoformat(dt_str)
    except ValueError:
        return _FAR_FUTURE


def compute_priority(
    departure_time: str,
    port_of_discharge: str,
    weight_class: str,
) -> Priority:
    """Return a (departure_unix, port, weight_rank) tuple.

    Tuples are directly comparable with < / >.
    Lower tuple  →  retrieved sooner  →  should be placed HIGHER in stack.
    Higher tuple →  retrieved later   →  should be placed LOWER in stack.

    Args:
        departure_time:    ISO-8601 string or empty.
        port_of_discharge: e.g. "PORT_03" or empty.
        weight_class:      "HEAVY", "MEDIUM", or "LIGHT".

    Returns:
        (unix_timestamp_float, port_string, weight_rank_int)
    """
    dt = parse_dt(departure_time)
    unix_ts = dt.timestamp()
    port = port_of_discharge or "ZZZ_UNKNOWN"
    rank = WEIGHT_RANK.get(weight_class, 1)  # default MEDIUM
    return (unix_ts, port, rank)


def priority_compatible(new_priority: Priority, top_priority: Priority) -> bool:
    """Return True if placing new_container ON TOP of top_container is OK.

    Rule: The container on top should be retrieved BEFORE (or same time as)
    the container below. So top_priority <= new_top_priority is fine only when
    we add on top — i.e., new_priority <= top_priority (new leaves sooner or
    same time as what's already on top).

    Wait — standard confusion: if new container goes ON TOP, it will be
    retrieved BEFORE the current top. So for zero reshuffles:
        new_priority <= top_priority
    means new container leaves sooner, which is good — it goes on top and
    will be pulled out before the current top.

    Actually the rule is: new container placed on top will be accessed FIRST.
    So if new container leaves LATER than the current top → BAD (reshuffle
    when current top needs to leave and new is on top of it).

    SAFE: new_priority <= top_priority  (new leaves sooner → fine on top)
    UNSAFE: new_priority > top_priority (new leaves later → would block top)
    """
    return new_priority <= top_priority


def stack_disorder_cost(
    new_priority: Priority,
    stack_priorities: list[Priority],
) -> float:
    """Compute the reshuffle cost of placing new container on this stack.

    Returns 0 if no future reshuffles predicted, positive otherwise.
    The cost = number of containers currently in stack that have a lower
    priority than new container (they leave sooner but will be below new).
    """
    if not stack_priorities:
        return 0.0
    cost = sum(1 for p in stack_priorities if p < new_priority)
    return float(cost)
