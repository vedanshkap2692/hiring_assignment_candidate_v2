"""
Pre-planned simulation: run the entire event sequence with our strategy,
but ALSO predict where reshuffled containers will go (since simulator is
deterministic). Use this to make even better placement decisions by
considering cascade effects.

Key idea: We can simulate the EXACT reshuffles because we know:
1. The complete event order (oracle)
2. The exact reshuffle policy (shortest stack in same block)
3. The initial yard state

So we pre-simulate everything, tracking where reshuffled containers end up,
and then optimize our placement decisions to minimize cascades.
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
from solution.strategy import SmartStackStrategy, NEVER_RETRIEVED


def pre_simulate(data_dir):
    """
    Pre-simulate: run through all events, tracking reshuffles.
    After each reshuffle, update the seq knowledge for reshuffled containers.
    Then run AGAIN with the updated knowledge.
    """
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    events = read_events(os.path.join(data_dir, "events.jsonl"))

    os.environ["DATA_DIR"] = data_dir
    
    # Phase 1: Run with current strategy, record all placement decisions
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)
    
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    placement_decisions = {}  # event_id -> Position
    total_reshuffles = 0
    total_retrievals = 0
    
    # Track which stacks have reshuffles happening
    reshuffle_hot_stacks = defaultdict(int)  # (block, bay, row) -> count of reshuffles
    
    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            position = strategy.place_container(yard, event)
            yard.place_container(container, position)
            placement_decisions[event.event_id] = position
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles += reshuffles
            
            if reshuffles > 0:
                reshuffle_hot_stacks[(pos.block, pos.bay, pos.row)] += reshuffles
                _do_retrieval(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)
            
            strategy.on_container_retrieved(event.container_id, pos, reshuffles)
    
    print(f"Phase 1 R/R: {total_reshuffles/total_retrievals:.4f} ({total_reshuffles}/{total_retrievals})")
    
    # Analysis: Which stacks are "hot" (cause many reshuffles)?
    print(f"\nTop 20 hot stacks:")
    hot_sorted = sorted(reshuffle_hot_stacks.items(), key=lambda x: -x[1])
    for (block, bay, row), count in hot_sorted[:20]:
        print(f"  {block} bay={bay} row={row}: {count} reshuffles")
    
    # Phase 2: Now re-run with awareness of hot stacks
    # Idea: AVOID placing containers in hot stacks (where initial state inversions cause reshuffles)
    # This keeps those stacks shorter, potentially reducing cascade depth
    
    print(f"\n--- Phase 2: Avoiding hot stacks ---")
    strategy2 = SmartStackStrategy()
    strategy2.initialize(yard_layout, initial_state)
    
    yard2 = YardState(yard_layout)
    yard2.load_initial_state(initial_state)
    
    hot_threshold = 2  # Stacks with >= this many reshuffles are "hot"
    hot_set = {k for k, v in reshuffle_hot_stacks.items() if v >= hot_threshold}
    print(f"Hot stacks (>= {hot_threshold} reshuffles): {len(hot_set)}")
    
    total_reshuffles2 = 0
    total_retrievals2 = 0
    avoided_hot = 0
    
    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            position = strategy2.place_container(yard2, event)
            
            # If the chosen position is a hot stack, try to find a better one
            stack_key = (position.block, position.bay, position.row)
            if stack_key in hot_set:
                # Find alternative with same RI but not hot
                alt_pos = _find_non_hot_alternative(yard2, strategy2, event, hot_set, position)
                if alt_pos is not None:
                    position = alt_pos
                    avoided_hot += 1
            
            yard2.place_container(container, position)
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals2 += 1
            pos = yard2.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard2.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles2 += reshuffles
            
            if reshuffles > 0:
                _do_retrieval(yard2, event.container_id, above, pos.block)
            else:
                yard2.remove_container(event.container_id)
            
            strategy2.on_container_retrieved(event.container_id, pos, reshuffles)
    
    print(f"Avoided hot stacks: {avoided_hot} times")
    print(f"Phase 2 R/R: {total_reshuffles2/total_retrievals2:.4f} ({total_reshuffles2}/{total_retrievals2})")
    print(f"Improvement: {total_reshuffles - total_reshuffles2} fewer reshuffles")


def _find_non_hot_alternative(yard, strategy, event, hot_set, current_pos):
    """Find an alternative position with RI=0 that's not in a hot stack."""
    cid = event.container_id
    my_seq = strategy._seq.get(cid, NEVER_RETRIEVED)
    
    best_pos = None
    best_key = (999, 999, float("inf"))
    
    for block_name, bi in yard.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                if (block_name, bay, row) in hot_set:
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
                
                if ri > 0:
                    continue  # Only accept RI=0
                
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")
                
                key = (ri, h, seq_gap)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and h == 0:
                        return best_pos
    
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
    pre_simulate(data_dir)
