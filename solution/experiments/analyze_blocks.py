"""
Experiment: Instead of just avoiding hot stacks, actively try to influence
WHERE reshuffled containers land by shaping the height profile within each block.

Key mechanism: The simulator picks the SHORTEST stack in the same block.
If we can make "safe" stacks (where a reshuffled container won't cause
inversions) be shorter than "dangerous" stacks, we guide reshuffled
containers to good locations.

Approach: During pre-simulation, for each reshuffle event, check if the
destination stack creates new inversions. If so, try to find an alternative
placement decision for OUR containers that would make a different stack
be the shortest (one where the reshuffled container fits better).

This is essentially a feedback-loop optimization.
"""

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Set

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Event, Position, Container
from src.yard_state import YardState
from src.event_reader import read_events

NEVER_RETRIEVED = float("inf")


def analyze_reshuffle_improvement_potential(data_dir):
    """
    Analyze: For each cascade reshuffle on test, could we have avoided it
    by placing our containers differently?
    """
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    
    # Load events raw for seq computation
    events_path = os.path.join(data_dir, "events.jsonl")
    with open(events_path) as f:
        events_raw = [json.loads(line) for line in f]

    events = read_events(events_path)

    # Build seq map (same as strategy)
    retrieval_queues = {}
    retrieval_seq = 0
    for ev in events_raw:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    consumed = {}
    placement_seq = {}
    for ev in events_raw:
        cid = ev["container_id"]
        etype = ev.get("type", "")
        if etype in ("LOAD", "TRUCK_DLVR"):
            consumed[cid] = consumed.get(cid, 0) + 1
        elif etype in ("DISCHARGE", "TRUCK_RECV"):
            n_consumed = consumed.get(cid, 0)
            seqs = retrieval_queues.get(cid, [])
            if n_consumed < len(seqs):
                placement_seq[ev["event_id"]] = seqs[n_consumed]
            else:
                placement_seq[ev["event_id"]] = NEVER_RETRIEVED

    seq_map = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    # Now let's look at each block independently and compute:
    # - How many containers WE place in each block
    # - How that affects the shortest-stack calculation during reshuffles

    # First: what is the initial height profile per block?
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    block_profiles = {}
    for block_name, bi in yard.blocks.items():
        heights = []
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard.get_stack_height(block_name, bay, row)
                heights.append(h)
        block_profiles[block_name] = {
            'min_h': min(heights),
            'max_h': max(heights),
            'avg_h': sum(heights)/len(heights),
            'empty': sum(1 for h in heights if h == 0),
            'full': sum(1 for h in heights if h == bi.tiers),
            'total_stacks': len(heights),
        }
    
    print(f"=== Block Height Profiles (Initial State): {data_dir} ===")
    for block in sorted(block_profiles.keys()):
        p = block_profiles[block]
        print(f"  {block}: min={p['min_h']} max={p['max_h']} avg={p['avg_h']:.1f} "
              f"empty={p['empty']} full={p['full']}/{p['total_stacks']}")

    # Now simulate and track: for each reshuffle, what block is it in,
    # and what is the destination stack?
    from solution.strategy import SmartStackStrategy
    
    os.environ["DATA_DIR"] = data_dir
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)
    
    yard2 = YardState(yard_layout)
    yard2.load_initial_state(initial_state)
    
    # Count our placements per block
    our_placements_per_block = defaultdict(int)
    reshuffles_per_block = defaultdict(int)
    cascade_per_block = defaultdict(int)
    reshuffled_set = set()
    
    total_reshuffles = 0
    total_retrievals = 0
    
    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            # Use pre-sim decisions
            eid = event.event_id
            if eid in strategy._placement_seq:
                seq_map[event.container_id] = strategy._placement_seq[eid]
            elif event.container_id not in seq_map:
                seq_map[event.container_id] = NEVER_RETRIEVED
            
            if eid in strategy._presim_decisions:
                position = strategy._presim_decisions[eid]
                if yard2.is_position_valid(position):
                    yard2.place_container(container, position)
                    our_placements_per_block[position.block] += 1
                    continue
            position = strategy._compute_placement(yard2, event)
            yard2.place_container(container, position)
            our_placements_per_block[position.block] += 1
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard2.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard2.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles += reshuffles
            
            if reshuffles > 0:
                reshuffles_per_block[pos.block] += reshuffles
                for cid in above:
                    if cid in reshuffled_set:
                        cascade_per_block[pos.block] += 1
                
                # Do retrieval with tracking
                temp_containers = []
                for cid in reversed(above):
                    info = yard2.get_container_info(cid)
                    removed_pos = yard2.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard2.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    reposition = _find_reshuffle_position(yard2, pos.block, cont)
                    if reposition:
                        yard2.place_container(cont, reposition)
                        reshuffled_set.add(cid)
                        
                        # Check: is this a bad landing?
                        cid_seq = seq_map.get(cid, NEVER_RETRIEVED)
                        dest_h = reposition.tier - 1
                        for t in range(1, dest_h + 1):
                            below_cid = yard2.get_container_at(
                                reposition.block, reposition.bay, reposition.row, t)
                            if below_cid and below_cid != cid:
                                below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                                if below_seq < cid_seq:
                                    # Bad landing - this will cause a future reshuffle
                                    break
            else:
                yard2.remove_container(event.container_id)

    print(f"\n=== Per-Block Analysis ===")
    print(f"Total: {total_reshuffles} reshuffles, {total_retrievals} retrievals, R/R={total_reshuffles/total_retrievals:.4f}")
    print(f"\n{'Block':6} {'Our Placements':15} {'Reshuffles':12} {'Cascade':10}")
    for block in sorted(set(list(our_placements_per_block.keys()) + list(reshuffles_per_block.keys()))):
        print(f"  {block:4}  {our_placements_per_block[block]:12}   {reshuffles_per_block[block]:10}   {cascade_per_block[block]:8}")
    
    # Check: do blocks with more of our placements have more cascade reshuffles?
    print(f"\n=== Correlation: Our Placements vs Cascade ===")
    for block in sorted(reshuffles_per_block.keys()):
        ratio = cascade_per_block[block] / max(reshuffles_per_block[block], 1)
        print(f"  {block}: {our_placements_per_block[block]} placements, "
              f"{reshuffles_per_block[block]} reshuffles, "
              f"{cascade_per_block[block]} cascade ({ratio:.0%})")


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
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/test"
    analyze_reshuffle_improvement_potential(data_dir)
