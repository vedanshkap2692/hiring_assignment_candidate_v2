"""
Test: two-pass strategy — first pass computes hot stacks from actual simulation,
second pass avoids them. Integrated as a single strategy.
"""

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Event, Position, Container
from src.yard_state import YardState
from src.event_reader import read_events

NEVER_RETRIEVED = float("inf")


def two_pass(data_dir):
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    events = read_events(os.path.join(data_dir, "events.jsonl"))

    os.environ["DATA_DIR"] = data_dir

    # Import strategy
    from solution.strategy import SmartStackStrategy

    # Pass 1: Run normally, track reshuffle positions
    strategy1 = SmartStackStrategy()
    strategy1.initialize(yard_layout, initial_state)

    yard1 = YardState(yard_layout)
    yard1.load_initial_state(initial_state)

    reshuffle_stacks = defaultdict(int)
    placement_decisions_p1 = {}

    total_reshuffles_p1 = 0
    total_retrievals_p1 = 0

    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            position = strategy1.place_container(yard1, event)
            yard1.place_container(container, position)
            placement_decisions_p1[event.event_id] = position

        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals_p1 += 1
            pos = yard1.get_container_position(event.container_id)
            if pos is None:
                continue

            above = yard1.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles_p1 += reshuffles

            if reshuffles > 0:
                reshuffle_stacks[(pos.block, pos.bay, pos.row)] += reshuffles
                _do_retrieval(yard1, event.container_id, above, pos.block)
            else:
                yard1.remove_container(event.container_id)

            strategy1.on_container_retrieved(event.container_id, pos, reshuffles)

    print(f"Pass 1 R/R: {total_reshuffles_p1/total_retrievals_p1:.4f} ({total_reshuffles_p1}/{total_retrievals_p1})")

    # Pass 2: Use reshuffle_stacks from pass 1 as additional hot stacks
    # Merge with the initial-state hot stacks already in the strategy
    strategy2 = SmartStackStrategy()
    strategy2.initialize(yard_layout, initial_state)

    # Add simulation-discovered hot stacks to the strategy's hot stacks
    for stack_key, count in reshuffle_stacks.items():
        if stack_key in strategy2._hot_stacks:
            strategy2._hot_stacks[stack_key] += count
        else:
            strategy2._hot_stacks[stack_key] = count

    yard2 = YardState(yard_layout)
    yard2.load_initial_state(initial_state)

    total_reshuffles_p2 = 0
    total_retrievals_p2 = 0

    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            position = strategy2.place_container(yard2, event)
            yard2.place_container(container, position)

        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals_p2 += 1
            pos = yard2.get_container_position(event.container_id)
            if pos is None:
                continue

            above = yard2.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles_p2 += reshuffles

            if reshuffles > 0:
                _do_retrieval(yard2, event.container_id, above, pos.block)
            else:
                yard2.remove_container(event.container_id)

            strategy2.on_container_retrieved(event.container_id, pos, reshuffles)

    print(f"Pass 2 R/R: {total_reshuffles_p2/total_retrievals_p2:.4f} ({total_reshuffles_p2}/{total_retrievals_p2})")
    print(f"Improvement: {total_reshuffles_p1 - total_reshuffles_p2} fewer reshuffles")


def _do_retrieval(yard, target_id, above, block):
    temp_containers = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        removed_pos = yard.remove_container(cid)
        if removed_pos and info:
            temp_containers.append((cid, info))
    yard.remove_container(target_id)
    for cid, cont in reversed(temp_containers):
        reposition = _find_reshuffle_position(yard, block, cont)
        if reposition:
            yard.place_container(cont, reposition)


def _find_reshuffle_position(yard, block, container):
    bi = yard.blocks.get(block)
    if not bi:
        return None
    best_pos = None
    best_height = bi.tiers + 1
    for bay in range(1, bi.bays + 1):
        for row in range(1, bi.rows + 1):
            h = yard.get_stack_height(block, bay, row)
            if h < bi.tiers and h < best_height:
                best_height = h
                best_pos = Position(block, bay, row, h + 1)
    if best_pos is None:
        for bname, binfo in yard.blocks.items():
            if bname == block:
                continue
            for bay in range(1, binfo.bays + 1):
                for row in range(1, binfo.rows + 1):
                    h = yard.get_stack_height(bname, bay, row)
                    if h < binfo.tiers and h < best_height:
                        best_height = h
                        best_pos = Position(bname, bay, row, h + 1)
                if best_pos is not None and best_height <= 1:
                    break
    return best_pos


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"
    two_pass(data_dir)
