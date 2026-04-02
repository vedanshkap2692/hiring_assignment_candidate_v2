#!/usr/bin/env python3
"""
Test different key orderings and composite scores for placement.

Current: (ri, hot, seq_gap, h) with lexicographic comparison
Let's try:
1. Different orderings of these 4 components
2. Composite weighted scores instead of lexicographic
3. Adding new components like block_hot_total, stack_fullness_ratio
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState
from src.event_reader import read_events
from src.simulator import Simulator

NEVER_RETRIEVED = float("inf")

data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"

with open(os.path.join(data_dir, "events.jsonl")) as f:
    events_raw = [json.loads(line) for line in f]
with open(os.path.join(data_dir, "initial_state.json")) as f:
    initial_state = json.load(f)
with open("data/yard_layout.json") as f:
    yard_layout = json.load(f)

events_parsed = read_events(os.path.join(data_dir, "events.jsonl"))


def build_seqs():
    seq_map = {}
    placement_seq = {}
    retrieval_queues = {}
    rseq = 0
    for ev in events_raw:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(rseq)
            rseq += 1
    consumed = {}
    for ev in events_raw:
        cid = ev["container_id"]
        etype = ev.get("type", "")
        if etype in ("LOAD", "TRUCK_DLVR"):
            consumed[cid] = consumed.get(cid, 0) + 1
        elif etype in ("DISCHARGE", "TRUCK_RECV"):
            nc = consumed.get(cid, 0)
            seqs = retrieval_queues.get(cid, [])
            placement_seq[ev["event_id"]] = seqs[nc] if nc < len(seqs) else NEVER_RETRIEVED
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED
    return seq_map, placement_seq, retrieval_queues


def compute_hot_stacks(seq_map):
    hot = {}
    pos_map = {}
    for entry in initial_state.get("containers", []):
        p = entry["position"]
        key = (p["block"], p["bay"], p["row"])
        if key not in pos_map:
            pos_map[key] = []
        pos_map[key].append((p["tier"], entry["container_id"]))
    for sk, tc in pos_map.items():
        tc.sort()
        if len(tc) <= 1:
            continue
        seqs = [seq_map.get(c, NEVER_RETRIEVED) for _, c in tc]
        inv = 0
        for i in range(len(seqs)):
            if seqs[i] == NEVER_RETRIEVED:
                continue
            for j in range(i + 1, len(seqs)):
                if seqs[j] > seqs[i]:
                    inv += 1
        if inv > 0:
            hot[sk] = inv
    return hot


# Compute block-level hot score
def compute_block_hot(hot_stacks):
    block_hot = {}
    for (bn, bay, row), inv in hot_stacks.items():
        block_hot[bn] = block_hot.get(bn, 0) + inv
    return block_hot


def find_reshuffle_pos(yard, block):
    bi = yard.blocks.get(block)
    if not bi:
        return None
    best_pos = None
    best_h = bi.tiers + 1
    for bay in range(1, bi.bays + 1):
        for row in range(1, bi.rows + 1):
            h = yard.get_stack_height(block, bay, row)
            if h < bi.tiers and h < best_h:
                best_h = h
                best_pos = Position(block, bay, row, h + 1)
    if best_pos is None:
        for bn, binfo in yard.blocks.items():
            if bn == block:
                continue
            for bay in range(1, binfo.bays + 1):
                for row in range(1, binfo.rows + 1):
                    h = yard.get_stack_height(bn, bay, row)
                    if h < binfo.tiers and h < best_h:
                        best_h = h
                        best_pos = Position(bn, bay, row, h + 1)
                if best_pos is not None and best_h <= 1:
                    break
    return best_pos


def do_retrieval_sim(yard, target_id, above, block):
    temp = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        rp = yard.remove_container(cid)
        if rp and info:
            temp.append((cid, info))
    yard.remove_container(target_id)
    for cid, cont in reversed(temp):
        reposition = find_reshuffle_pos(yard, block)
        if reposition:
            yard.place_container(cont, reposition)


def do_placement(yard_state, event, seq_map, placement_seq, hot_stacks, key_fn):
    cid = event.container_id
    eid = event.event_id
    if eid in placement_seq:
        seq_map[cid] = placement_seq[eid]
    elif cid not in seq_map:
        seq_map[cid] = NEVER_RETRIEVED
    my_seq = seq_map.get(cid, NEVER_RETRIEVED)

    best_pos = None
    best_key = None
    for bn, bi in yard_state.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard_state.get_stack_height(bn, bay, row)
                if h >= bi.tiers:
                    continue
                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    bc = yard_state.get_container_at(bn, bay, row, tier)
                    if bc:
                        bs = seq_map.get(bc, NEVER_RETRIEVED)
                        if bs < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = bs
                hot = hot_stacks.get((bn, bay, row), 0)
                if h == 0:
                    sg = 0.0
                elif top_seq >= my_seq:
                    sg = top_seq - my_seq
                else:
                    sg = float("inf")
                
                key = key_fn(ri, hot, sg, h, bi.tiers)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pos = Position(bn, bay, row, h + 1)
                    if key[0] == 0 and key[1] == 0 and h == 0:
                        return best_pos
    if best_pos is None:
        best_h = float("inf")
        for bn, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(bn, bay, row)
                    if h < bi.tiers and h < best_h:
                        best_h = h
                        best_pos = Position(bn, bay, row, h + 1)
                        if best_h == 0:
                            return best_pos
    return best_pos


def presim(seq_map, placement_seq, hot_stacks, key_fn):
    from src.models import Event as EvModel
    parsed = []
    for ev in events_raw:
        parsed.append(EvModel(
            event_id=ev["event_id"], timestamp=ev.get("timestamp", ""),
            type=ev["type"], container_id=ev["container_id"],
            size=ev.get("size", 20), weight_class=ev.get("weight_class", "MEDIUM"),
            vessel_id=ev.get("vessel_id", ""),
            port_of_discharge=ev.get("port_of_discharge", ""),
            departure_time=ev.get("departure_time", ""),
        ))

    base_hot = dict(hot_stacks)
    decisions = {}

    for iteration in range(2):
        ys = YardState(yard_layout)
        ys.load_initial_state(initial_state)
        rs = {}

        for event in parsed:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                cont = event.to_container()
                pos = do_placement(ys, event, seq_map, placement_seq, hot_stacks, key_fn)
                ys.place_container(cont, pos)
                if iteration == 1:
                    decisions[event.event_id] = pos
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = ys.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = ys.get_containers_above(event.container_id)
                if above:
                    sk = (pos.block, pos.bay, pos.row)
                    rs[sk] = rs.get(sk, 0) + len(above)
                    do_retrieval_sim(ys, event.container_id, above, pos.block)
                else:
                    ys.remove_container(event.container_id)

        hot_stacks_new = dict(base_hot)
        for sk, c in rs.items():
            hot_stacks_new[sk] = hot_stacks_new.get(sk, 0) + c
        hot_stacks = hot_stacks_new

    return decisions, hot_stacks


def run_test(label, key_fn):
    sm, ps, rq = build_seqs()
    hs = compute_hot_stacks(sm)
    
    sm_copy = dict(sm)
    decisions, hs_updated = presim(sm_copy, ps, hs, key_fn)

    # Restore initial seq
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = rq.get(cid, [])
        sm_copy[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    final_sm = sm_copy
    final_ps = ps
    final_hs = hs_updated
    final_decisions = decisions

    class S(PlacementStrategy):
        def initialize(self2, yl, ist):
            pass
        def place_container(self2, yard_state, event):
            eid = event.event_id
            if eid in final_decisions:
                p = final_decisions[eid]
                if yard_state.is_position_valid(p):
                    return p
            return do_placement(yard_state, event, final_sm, final_ps, final_hs, key_fn)
        def on_container_retrieved(self2, cid, pos, r):
            pass
        def on_event(self2, event):
            pass

    os.environ["DATA_DIR"] = data_dir
    strat = S()
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    sim = Simulator(yard, strat)
    stats = sim.run(events_parsed)
    print(f"  {label}: reshuffles={stats.total_reshuffles}, R/R={stats.reshuffles_per_retrieval:.4f}")
    return stats.total_reshuffles


print(f"Dataset: {data_dir}\n")

# Key functions to test
keys = {
    # Current best: (ri, hot, gap, h)
    "current": lambda ri, hot, sg, h, tiers: (ri, hot, sg, h),
    
    # Try: (ri, hot_binary, gap, h) -- simplify hot to binary
    "hot_binary": lambda ri, hot, sg, h, tiers: (ri, 1 if hot > 0 else 0, sg, h),
    
    # Try: (ri, hot, h, gap) -- original ordering (height before gap)
    "h_before_gap": lambda ri, hot, sg, h, tiers: (ri, hot, h, sg),
    
    # Try: (ri, gap, hot, h) -- gap before hot
    "gap_before_hot": lambda ri, hot, sg, h, tiers: (ri, sg, hot, h),
    
    # Try: (ri, hot, gap, fullness) -- use fullness ratio instead of height
    "fullness": lambda ri, hot, sg, h, tiers: (ri, hot, sg, h / max(tiers, 1)),
    
    # Try: Adding hot*h interaction term
    "hot_x_h": lambda ri, hot, sg, h, tiers: (ri, hot * (h + 1), sg, h),
    
    # Try: Penalty for near-full stacks (height >= 3)
    "near_full_penalty": lambda ri, hot, sg, h, tiers: (ri, hot, 1 if h >= 3 else 0, sg, h),
    
    # Try: Avoid height 4 (one slot left) even more than hot
    "avoid_tier4": lambda ri, hot, sg, h, tiers: (ri, 2 if h >= tiers - 1 else hot, sg, h),
    
    # Try: weighted score instead of lexicographic
    "weighted": lambda ri, hot, sg, h, tiers: (ri, hot * 10 + h + (0 if sg == float("inf") else min(sg/10000, 1))),
    
    # Try: (ri, hot, gap, 0-vs-nonzero-h, h) - prefer empty stacks strongly
    "prefer_empty": lambda ri, hot, sg, h, tiers: (ri, hot, sg, 0 if h == 0 else 1, h),
}

results = {}
for name, fn in keys.items():
    r = run_test(name, fn)
    results[name] = r

print("\nSummary:")
for name, r in sorted(results.items(), key=lambda x: x[1]):
    diff = r - results["current"]
    print(f"  {name}: {r} ({'+' if diff > 0 else ''}{diff})")
