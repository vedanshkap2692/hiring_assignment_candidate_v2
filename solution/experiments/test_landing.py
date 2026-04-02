"""
Test: What if we reserve empty stacks in each block as "landing zones"
for reshuffled containers? The simulator always puts reshuffled containers
on the shortest stack in the same block. If we keep some stacks empty,
reshuffled containers land there instead of on top of other containers.
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Event, Position, Container
from src.yard_state import YardState
from src.event_reader import read_events
from solution.strategy import SmartStackStrategy, NEVER_RETRIEVED


def test_landing_zones(data_dir, reserve_pct=0.05):
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    events = read_events(os.path.join(data_dir, "events.jsonl"))

    os.environ["DATA_DIR"] = data_dir
    
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    # Identify stacks that start empty - these are natural landing zones
    empty_stacks_by_block = defaultdict(set)
    for block_name, bi in yard.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard.get_stack_height(block_name, bay, row)
                if h == 0:
                    empty_stacks_by_block[block_name].add((bay, row))

    # Reserve a fraction of stacks in each block
    reserved = set()
    for block_name, empties in empty_stacks_by_block.items():
        bi = yard.blocks[block_name]
        total_stacks = bi.bays * bi.rows
        n_reserve = max(1, int(total_stacks * reserve_pct))
        for i, (bay, row) in enumerate(sorted(empties)):
            if i >= n_reserve:
                break
            reserved.add((block_name, bay, row))

    print(f"Reserved {len(reserved)} stacks as landing zones ({reserve_pct*100:.0f}%)")

    total_reshuffles = 0
    total_retrievals = 0
    
    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            # Get strategy's preferred position
            position = strategy.place_container(yard, event)
            
            # If it's in a reserved stack, find alternative
            stack_key = (position.block, position.bay, position.row)
            if stack_key in reserved:
                alt = _find_non_reserved(yard, strategy, event, reserved)
                if alt is not None:
                    position = alt
            
            yard.place_container(container, position)

        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                _do_retrieval(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)
            strategy.on_container_retrieved(event.container_id, pos, len(above))

    print(f"R/R: {total_reshuffles/total_retrievals:.4f} ({total_reshuffles}/{total_retrievals})")


def _find_non_reserved(yard, strategy, event, reserved):
    cid = event.container_id
    my_seq = strategy._seq.get(cid, NEVER_RETRIEVED)
    best_pos = None
    best_key = (999, 999, 999, float("inf"))
    
    for block_name, bi in yard.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                if (block_name, bay, row) in reserved:
                    continue
                h = yard.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = strategy._seq.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq
                hot = strategy._hot_stacks.get((block_name, bay, row), 0)
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")
                key = (ri, hot, h, seq_gap)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
    return best_pos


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
    pct = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    test_landing_zones(data_dir, pct)
