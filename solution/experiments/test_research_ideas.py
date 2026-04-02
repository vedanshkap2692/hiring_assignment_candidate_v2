#!/usr/bin/env python3
"""
Test research-inspired optimization ideas for the container placement strategy.

Ideas from literature:
1. Reshuffle-aware RI: Account for containers that will be reshuffled onto a stack
2. N-step look-ahead: Simulate next N events to evaluate placement quality
3. More pre-sim iterations with convergence detection
4. Support-capability preservation (from SOA paper)
5. Block-level departure grouping
"""

import json
import os
import sys
import time
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import Container, Event, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")

# ─── Data loading helpers ─────────────────────────────────────────
DATA_DIR = os.environ.get("DATA_DIR", "data/train")

def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    layout_path = os.path.join(base, "data", "yard_layout.json")
    init_path = os.path.join(base, DATA_DIR, "initial_state.json")
    events_path = os.path.join(base, DATA_DIR, "events.jsonl")
    
    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(init_path) as f:
        initial_state = json.load(f)
    with open(events_path) as f:
        events_data = [json.loads(line) for line in f]
    return yard_layout, initial_state, events_data


def build_retrieval_data(events_data, initial_state):
    """Build retrieval queues and placement seq maps."""
    retrieval_queues = {}
    retrieval_seq = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    placement_seq = {}
    consumed = {}
    for ev in events_data:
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

    return retrieval_queues, placement_seq, seq_map


def compute_hot_stacks(initial_state, seq_map):
    """Compute initial inversion hot stacks."""
    pos_map = {}
    for entry in initial_state.get("containers", []):
        p = entry["position"]
        key = (p["block"], p["bay"], p["row"])
        if key not in pos_map:
            pos_map[key] = []
        pos_map[key].append((p["tier"], entry["container_id"]))

    hot_stacks = {}
    for stack_key, tier_cids in pos_map.items():
        tier_cids.sort()
        if len(tier_cids) <= 1:
            continue
        seqs = [seq_map.get(cid, NEVER_RETRIEVED) for _, cid in tier_cids]
        inv_count = 0
        for i in range(len(seqs)):
            if seqs[i] == NEVER_RETRIEVED:
                continue
            for j in range(i + 1, len(seqs)):
                if seqs[j] > seqs[i]:
                    inv_count += 1
        if inv_count > 0:
            hot_stacks[stack_key] = inv_count
    return hot_stacks


def find_reshuffle_pos(yard, block):
    """Find position for reshuffled container (mirrors simulator)."""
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


def do_retrieval_sim(yard, target_id, above, block, dest_stacks=None):
    """Simulate a retrieval with reshuffles."""
    temp_containers = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        removed_pos = yard.remove_container(cid)
        if removed_pos and info:
            temp_containers.append((cid, info))
    yard.remove_container(target_id)
    for cid, cont in reversed(temp_containers):
        reposition = find_reshuffle_pos(yard, block)
        if reposition:
            yard.place_container(cont, reposition)
            if dest_stacks is not None:
                dest_key = (reposition.block, reposition.bay, reposition.row)
                dest_stacks[dest_key] = dest_stacks.get(dest_key, 0) + 1


def greedy_fallback(yard_state):
    best_pos = None
    best_height = float("inf")
    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h < bi.tiers and h < best_height:
                    best_height = h
                    best_pos = Position(block_name, bay, row, h + 1)
                    if best_height == 0:
                        return best_pos
    return best_pos


def parse_events(events_data):
    parsed = []
    for ev in events_data:
        parsed.append(Event(
            event_id=ev["event_id"],
            timestamp=ev.get("timestamp", ""),
            type=ev["type"],
            container_id=ev["container_id"],
            size=ev.get("size", 20),
            weight_class=ev.get("weight_class", "MEDIUM"),
            vessel_id=ev.get("vessel_id", ""),
            port_of_discharge=ev.get("port_of_discharge", ""),
            departure_time=ev.get("departure_time", ""),
        ))
    return parsed


# ─── Placement functions ──────────────────────────────────────────

def compute_placement_baseline(yard_state, event, seq_map, placement_seq, hot_stacks):
    """Current best: (ri, hot, seq_gap, h)."""
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, 999, float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq
                hot = hot_stacks.get((block_name, bay, row), 0)
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")
                key = (ri, hot, seq_gap, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and hot == 0 and h == 0:
                        return best_pos
    return best_pos or greedy_fallback(yard_state)


def compute_placement_reshuffle_aware(yard_state, event, seq_map, placement_seq, 
                                       hot_stacks, reshuffle_incoming):
    """Idea 1: Reshuffle-aware RI.
    
    Account for containers that pre-sim shows will be reshuffled onto a stack.
    If pre-sim knows N containers will land on this stack and they have earlier
    retrieval than us, that increases effective RI.
    """
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, 999, float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq

                # Add reshuffle incoming penalty
                stack_key = (block_name, bay, row)
                incoming = reshuffle_incoming.get(stack_key, 0)
                # Penalize stacks that will receive reshuffled containers
                hot = hot_stacks.get(stack_key, 0) + incoming

                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")
                key = (ri, hot, seq_gap, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and hot == 0 and h == 0:
                        return best_pos
    return best_pos or greedy_fallback(yard_state)


def compute_placement_support_cap(yard_state, event, seq_map, placement_seq, hot_stacks):
    """Idea 2: Support-capability preservation (SOA-inspired).
    
    Instead of just seq_gap, compute 'support capability' = min seq in stack.
    Prefer placing on stacks where our container won't destroy support capability,
    i.e., prefer stacks where all containers below have seq >= our seq.
    Also prefer stacks where seq gap to min-seq is minimal (tight grouping).
    """
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, 999, float("inf"), float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                min_seq = NEVER_RETRIEVED
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if below_seq < min_seq:
                            min_seq = below_seq
                        if tier == h:
                            top_seq = below_seq
                
                hot = hot_stacks.get((block_name, bay, row), 0)
                
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")

                # Support-cap gap: how far our seq is from the stack's min seq
                # Prefer placing on stacks with nearby min_seq (tight departure grouping)
                if h == 0:
                    support_gap = 0.0
                elif min_seq >= my_seq:
                    support_gap = min_seq - my_seq  # We're earlier; our seq gives new min
                else:
                    support_gap = my_seq - min_seq  # We're later; gap to earliest

                key = (ri, hot, seq_gap, support_gap, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and hot == 0 and h == 0:
                        return best_pos
    return best_pos or greedy_fallback(yard_state)


def compute_placement_max_seq_below(yard_state, event, seq_map, placement_seq, hot_stacks):
    """Idea 3: Max-seq-below tiebreaker (Zheng-inspired).
    
    For RI=0 stacks, prefer the one where the minimum seq below is JUST above ours.
    This is analogous to the SOA's 'q_s just greater than n_r' strategy.
    """
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, 999, float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                min_seq_below = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if below_seq < min_seq_below:
                            min_seq_below = below_seq
                
                hot = hot_stacks.get((block_name, bay, row), 0)
                
                # For RI=0 stacks, we want to preserve support capability:
                # Place on stack with min_seq JUST above our seq (closest match).
                # This keeps more "room" on other stacks for later containers.
                if h == 0:
                    min_gap = 0.0
                elif min_seq_below >= my_seq:
                    min_gap = min_seq_below - my_seq  # smaller = tighter = better
                else:
                    min_gap = float("inf")  # RI > 0 case

                key = (ri, hot, min_gap, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and hot == 0 and h == 0:
                        return best_pos
    return best_pos or greedy_fallback(yard_state)


def compute_placement_weighted_hot(yard_state, event, seq_map, placement_seq, hot_stacks):
    """Idea 4: Weighted hot + seq_gap combined score.
    
    Instead of pure lexicographic, use a weighted composite for hot + seq_gap.
    """
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq
                
                hot = hot_stacks.get((block_name, bay, row), 0)
                
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")

                # Weighted score combining hot avoidance and height
                combined = hot * 1000 + seq_gap + h * 0.1
                key = (ri, combined, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
    return best_pos or greedy_fallback(yard_state)


def compute_placement_blocking_risk(yard_state, event, seq_map, placement_seq, hot_stacks):
    """Idea 5: Blocking-risk scoring (Zheng φ1 inspired).
    
    For each candidate stack, compute how many containers in the stack
    will need to be retrieved AFTER us but are BELOW some container 
    retrieved BEFORE us. This measures cascading risk.
    """
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, 999, 999, float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                top_seq = NEVER_RETRIEVED
                stack_seqs = []
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        stack_seqs.append(below_seq)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq
                
                # After placing our container at top, what's the blocking risk?
                # Count inversions in the stack including our new container.
                all_seqs = stack_seqs + [my_seq]
                blocking_risk = 0
                for i in range(len(all_seqs)):
                    if all_seqs[i] == NEVER_RETRIEVED:
                        continue
                    for j in range(i + 1, len(all_seqs)):
                        if all_seqs[j] > all_seqs[i]:
                            blocking_risk += 1

                hot = hot_stacks.get((block_name, bay, row), 0)
                
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")

                key = (ri, hot, blocking_risk, seq_gap, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and hot == 0 and blocking_risk == 0 and h == 0:
                        return best_pos
    return best_pos or greedy_fallback(yard_state)


def compute_placement_capacity_preservation(yard_state, event, seq_map, placement_seq, hot_stacks):
    """Idea 6: Capacity preservation (prefer keeping tall stacks available).
    
    Instead of pure height, penalize placing on stacks that are near-full
    proportional to how many containers below need retrieval.
    Zheng's φ3: available height consideration.
    """
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = (999, 999, float("inf"), 999)

    for block_name, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard_state.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq
                
                hot = hot_stacks.get((block_name, bay, row), 0)
                
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")

                # Available capacity: remaining tiers
                remaining = bi.tiers - h - 1  # after placing our container
                # Prefer stacks with MORE remaining capacity (invert for min)
                # But only as tiebreaker when ri, hot, seq_gap are equal
                key = (ri, hot, seq_gap, -remaining)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
                    if ri == 0 and hot == 0 and h == 0:
                        return best_pos
    return best_pos or greedy_fallback(yard_state)


# ─── Simulation runner ────────────────────────────────────────────

def run_simulation(yard_layout, initial_state, parsed_events, seq_map, placement_seq,
                   hot_stacks, placement_fn, fn_kwargs=None):
    """Run full simulation with a given placement function."""
    seq_copy = dict(seq_map)
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    total_reshuffles = 0
    total_retrievals = 0

    for event in parsed_events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            kwargs = fn_kwargs or {}
            position = placement_fn(yard, event, seq_copy, placement_seq, hot_stacks, **kwargs)
            if position:
                yard.place_container(container, position)
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                do_retrieval_sim(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)

    return total_reshuffles, total_retrievals


def run_presim(yard_layout, initial_state, parsed_events, seq_map, placement_seq,
               hot_stacks_base, num_iterations, placement_fn):
    """Run pre-simulation iterations and return updated hot_stacks + decisions."""
    seq_work = dict(seq_map)
    presim_decisions = {}
    hot_stacks = dict(hot_stacks_base)

    for iteration in range(num_iterations):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        reshuffle_dest_stacks = {}
        
        # Restore initial seq values
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            if cid in seq_map:
                seq_work[cid] = seq_map[cid]

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = placement_fn(yard_sim, event, seq_work, placement_seq, hot_stacks)
                yard_sim.place_container(container, position)
                if iteration == num_iterations - 1:
                    presim_decisions[event.event_id] = position
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    stack_key = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[stack_key] = reshuffle_stacks.get(stack_key, 0) + len(above)
                    do_retrieval_sim(yard_sim, event.container_id, above, pos.block, reshuffle_dest_stacks)
                else:
                    yard_sim.remove_container(event.container_id)

        # Merge into hot_stacks
        hot_stacks = dict(hot_stacks_base)
        for sk, count in reshuffle_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count
        for sk, count in reshuffle_dest_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count

    return hot_stacks, presim_decisions


def run_with_presim_decisions(yard_layout, initial_state, parsed_events, seq_map,
                               placement_seq, hot_stacks, presim_decisions, placement_fn):
    """Run simulation using pre-sim decisions where available."""
    seq_copy = dict(seq_map)
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    total_reshuffles = 0
    total_retrievals = 0

    for event in parsed_events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            # Try pre-sim decision first
            eid = event.event_id
            if eid in presim_decisions:
                pos = presim_decisions[eid]
                if yard.is_position_valid(pos):
                    yard.place_container(container, pos)
                    # Update seq
                    cid = event.container_id
                    if eid in placement_seq:
                        seq_copy[cid] = placement_seq[eid]
                    elif cid not in seq_copy:
                        seq_copy[cid] = NEVER_RETRIEVED
                    continue
            # Fallback to live
            position = placement_fn(yard, event, seq_copy, placement_seq, hot_stacks)
            if position:
                yard.place_container(container, position)
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                do_retrieval_sim(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)

    return total_reshuffles, total_retrievals


# ─── Main experiments ─────────────────────────────────────────────

def main():
    print(f"Loading data from {DATA_DIR}...")
    yard_layout, initial_state, events_data = load_data()
    retrieval_queues, placement_seq, seq_map = build_retrieval_data(events_data, initial_state)
    hot_stacks_base = compute_hot_stacks(initial_state, seq_map)
    parsed_events = parse_events(events_data)
    
    total_retrievals_expected = sum(1 for ev in parsed_events if ev.type in ("LOAD", "TRUCK_DLVR"))
    print(f"Total retrievals: {total_retrievals_expected}")
    print(f"Initial hot stacks: {len(hot_stacks_base)}")
    print()

    # Run baseline with current 3-iteration pre-sim
    print("=" * 60)
    print("BASELINE: 3-iter presim + (ri, hot, seq_gap, h)")
    t0 = time.time()
    hot_stacks_3, decisions_3 = run_presim(
        yard_layout, initial_state, parsed_events, dict(seq_map), placement_seq,
        hot_stacks_base, 3, compute_placement_baseline)
    reshuffles, retrievals = run_with_presim_decisions(
        yard_layout, initial_state, parsed_events, seq_map, placement_seq,
        hot_stacks_3, decisions_3, compute_placement_baseline)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
    print()

    # Test idea: more presim iterations (5, 7)
    for n_iter in [5, 7]:
        print(f"TEST: {n_iter}-iter presim + baseline")
        t0 = time.time()
        hot_n, decisions_n = run_presim(
            yard_layout, initial_state, parsed_events, dict(seq_map), placement_seq,
            hot_stacks_base, n_iter, compute_placement_baseline)
        reshuffles, retrievals = run_with_presim_decisions(
            yard_layout, initial_state, parsed_events, seq_map, placement_seq,
            hot_n, decisions_n, compute_placement_baseline)
        elapsed = time.time() - t0
        print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
        print()

    # Test idea: blocking risk scoring
    print("TEST: 3-iter presim + blocking_risk scoring")
    t0 = time.time()
    hot_br, decisions_br = run_presim(
        yard_layout, initial_state, parsed_events, dict(seq_map), placement_seq,
        hot_stacks_base, 3, compute_placement_blocking_risk)
    reshuffles, retrievals = run_with_presim_decisions(
        yard_layout, initial_state, parsed_events, seq_map, placement_seq,
        hot_br, decisions_br, compute_placement_blocking_risk)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
    print()

    # Test idea: min-gap (support capability preservation)
    print("TEST: 3-iter presim + min_gap (SOA-inspired)")
    t0 = time.time()
    hot_mg, decisions_mg = run_presim(
        yard_layout, initial_state, parsed_events, dict(seq_map), placement_seq,
        hot_stacks_base, 3, compute_placement_max_seq_below)
    reshuffles, retrievals = run_with_presim_decisions(
        yard_layout, initial_state, parsed_events, seq_map, placement_seq,
        hot_mg, decisions_mg, compute_placement_max_seq_below)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
    print()

    # Test idea: support-cap with extra tiebreaker  
    print("TEST: 3-iter presim + support_cap scoring")
    t0 = time.time()
    hot_sc, decisions_sc = run_presim(
        yard_layout, initial_state, parsed_events, dict(seq_map), placement_seq,
        hot_stacks_base, 3, compute_placement_support_cap)
    reshuffles, retrievals = run_with_presim_decisions(
        yard_layout, initial_state, parsed_events, seq_map, placement_seq,
        hot_sc, decisions_sc, compute_placement_support_cap)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
    print()

    # Test idea: capacity preservation
    print("TEST: 3-iter presim + capacity_preservation")
    t0 = time.time()
    hot_cp, decisions_cp = run_presim(
        yard_layout, initial_state, parsed_events, dict(seq_map), placement_seq,
        hot_stacks_base, 3, compute_placement_capacity_preservation)
    reshuffles, retrievals = run_with_presim_decisions(
        yard_layout, initial_state, parsed_events, seq_map, placement_seq,
        hot_cp, decisions_cp, compute_placement_capacity_preservation)
    elapsed = time.time() - t0
    print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
    print()

    # Test combinations: best placement fn + more iterations
    print("=" * 60)
    print("COMBINATIONS")
    print("=" * 60)
    
    # blocking_risk with more iterations
    for n_iter in [5, 7]:
        print(f"TEST: {n_iter}-iter presim + blocking_risk")
        t0 = time.time()
        hot_br_n, decisions_br_n = run_presim(
            yard_layout, initial_state, parsed_events, dict(seq_map), placement_seq,
            hot_stacks_base, n_iter, compute_placement_blocking_risk)
        reshuffles, retrievals = run_with_presim_decisions(
            yard_layout, initial_state, parsed_events, seq_map, placement_seq,
            hot_br_n, decisions_br_n, compute_placement_blocking_risk)
        elapsed = time.time() - t0
        print(f"  Reshuffles: {reshuffles}, R/R: {reshuffles/retrievals:.4f}, Time: {elapsed:.1f}s")
        print()


if __name__ == "__main__":
    main()
