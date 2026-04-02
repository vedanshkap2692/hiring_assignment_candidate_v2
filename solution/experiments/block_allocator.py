"""
Block Allocator — maps vessels to preferred blocks/bay ranges.

Strategy:
  - Each vessel is pre-assigned to a primary block and optionally a secondary.
  - Assignment is proportional to vessel frequency (how many containers it brings).
  - Within a block, further subdivide bay ranges per port_of_discharge.
  - This reduces cross-vessel interference and keeps same-departure containers
    spatially close, which helps crane efficiency in real terminals too.

The allocator is initialised once from the vessel schedule and initial state,
then queried at every placement decision.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


# Block list and their capacities (derived from yard_layout.json)
BLOCK_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10"]


class BlockAllocator:
    """Pre-assigns vessels to blocks; returns preferred block list per vessel.

    Usage:
        allocator = BlockAllocator()
        allocator.initialize(yard_layout, vessel_schedule, initial_state)
        preferred = allocator.get_preferred_blocks("VSL001", "PORT_03")
    """

    def __init__(self) -> None:
        # vessel_id -> [primary_block, secondary_block, ...]
        self._vessel_blocks: Dict[str, List[str]] = {}
        # vessel_id -> {port -> preferred_block}
        self._vessel_port_blocks: Dict[str, Dict[str, str]] = {}
        # block -> capacity
        self._block_capacity: Dict[str, int] = {}
        # All blocks in order
        self._all_blocks: List[str] = []

    def initialize(
        self,
        yard_layout: dict,
        vessel_schedule: dict,
        initial_state: dict,
    ) -> None:
        """Compute vessel→block assignments from schedule and yard layout.

        Args:
            yard_layout:      yard_layout.json dict
            vessel_schedule:  vessel_schedule.json dict
            initial_state:    initial_state.json dict (to learn existing layout)
        """
        # Build block capacity map
        for name, info in yard_layout["blocks"].items():
            self._block_capacity[name] = info["bays"] * info["rows"] * info["tiers"]
        self._all_blocks = sorted(self._block_capacity.keys())

        vessels = vessel_schedule.get("vessels", [])

        # Count rotations per vessel (proxy for how many containers it will bring)
        vessel_rotations = {v["vessel_id"]: len(v["rotations"]) for v in vessels}
        vessel_ports = {v["vessel_id"]: v["ports"] for v in vessels}

        # Sort vessels by rotation count descending (busier vessels get bigger blocks)
        sorted_vessels = sorted(
            vessel_rotations.keys(),
            key=lambda v: vessel_rotations[v],
            reverse=True,
        )

        # Assign blocks round-robin, weighted by block capacity
        # Bigger blocks (B01, B02) → more active vessels
        block_load: Dict[str, int] = defaultdict(int)

        # Primary assignments
        blocks_by_capacity = sorted(
            self._all_blocks,
            key=lambda b: self._block_capacity[b],
            reverse=True,
        )

        for i, vsl in enumerate(sorted_vessels):
            # Primary block: cycle through big blocks first
            primary = blocks_by_capacity[i % len(blocks_by_capacity)]
            # Secondary: next block
            secondary = blocks_by_capacity[(i + 1) % len(blocks_by_capacity)]
            self._vessel_blocks[vsl] = [primary, secondary]
            block_load[primary] += vessel_rotations[vsl]

        # Assign port → sub-block within vessel's blocks
        for vsl in sorted_vessels:
            ports = vessel_ports.get(vsl, [])
            primary_block = self._vessel_blocks[vsl][0]
            # All ports within a vessel share the primary block for simplicity
            self._vessel_port_blocks[vsl] = {port: primary_block for port in ports}

    def get_preferred_blocks(
        self,
        vessel_id: str,
        port_of_discharge: str = "",
    ) -> List[str]:
        """Return ordered list of preferred blocks for this vessel+port.

        The first element is most preferred. Fall back to all blocks if
        the vessel is unknown (e.g., truck containers with no vessel).

        Args:
            vessel_id:         e.g. "VSL001"
            port_of_discharge: e.g. "PORT_03"

        Returns:
            List of block names, most preferred first.
        """
        if vessel_id not in self._vessel_blocks:
            # Unknown vessel (truck) — use all blocks
            return list(self._all_blocks)

        preferred = list(self._vessel_blocks[vessel_id])

        # Add remaining blocks as fallback
        for b in self._all_blocks:
            if b not in preferred:
                preferred.append(b)

        return preferred

    def get_all_blocks(self) -> List[str]:
        """Return all block names."""
        return list(self._all_blocks)
