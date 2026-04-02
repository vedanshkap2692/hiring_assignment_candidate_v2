#!/usr/bin/env python3
"""
Precise analysis: for each cascade reshuffle, identify the exact destination
chosen by simulator (first min-height in scan order) and the alternative
RI=0 stacks. Can we manipulate the height landscape so the simulator 
picks the RI=0 stack instead?
"""

import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import Event, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")
DATA_DIR = os.environ.get("DATA_DIR", "data/train")


def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(base, DATA_DIR, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(base, DATA_DIR, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]
    return yard_layout, initial_state, events_data


def build_retrieval_data(events_data, initial_state):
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


def find_reshuffle_pos_with_analysis(yard, block, container_seq, seq_map):
    """Find reshuffle position AND analyze all candidates at min height."""
    bi = yard.blocks.get(block)
    if not bi:
        return None, []
    
    # First pass: find min height
    min_h = bi.tiers + 1
    for bay in range(1, bi.bays + 1):
        for row in range(1, bi.rows + 1):
            h = yard.get_stack_height(block, bay, row)
            if h < bi.tiers and h < min_h:
                min_h = h
    
    if min_h >= bi.tiers:
        return None, []
    
    # Second pass: collect all stacks at min height
    candidates = []
    for bay in range(1, bi.bays + 1):
        for row in range(1, bi.rows + 1):
            h = yard.get_stack_height(block, bay, row)
            if h == min_h and h < bi.tiers:
                # Compute RI for this container at this stack
                ri = 0
                for tier in range(1, h + 1):
                    below_cid = yard.get_container_at(block, bay, row, tier)
                    if below_cid:
                        below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < container_seq:
                            ri += 1
                candidates.append({
                    'bay': bay,
                    'row': row,
                    'h': h,
                    'ri': ri,
                    'pos': Position(block, bay, row, h + 1),
                })
    
    # Simulator picks the first one (lowest bay, lowest row)
    chosen = candidates[0] if candidates else None
    chosen_pos = chosen['pos'] if chosen else None
    
    return chosen_pos, candidates


def find_reshuffle_pos(yard, block):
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
    return best_pos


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


def main():
    print(f"Loading data from {DATA_DIR}...")
    yard_layout, initial_state, events_data = load_data()
    _, placement_seq, seq_map = build_retrieval_data(events_data, initial_state)
    hot_stacks_base = compute_hot_stacks(initial_state, seq_map)
    parsed_events = parse_events(events_data)
    
    # Build hot_stacks via 3-iter presim
    seq_work = dict(seq_map)
    hot_stacks = dict(hot_stacks_base)
    for iteration in range(3):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        reshuffle_dest_stacks = {}
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            if cid in seq_map:
                seq_work[cid] = seq_map[cid]
        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                cid = event.container_id
                eid = event.event_id
                if eid in placement_seq:
                    seq_work[cid] = placement_seq[eid]
                elif cid not in seq_work:
                    seq_work[cid] = NEVER_RETRIEVED
                my_seq = seq_work.get(cid, NEVER_RETRIEVED)
                best_pos = None
                best_key = (999, 999, float("inf"), 999)
                for bn, bi in yard_sim.blocks.items():
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard_sim.get_stack_height(bn, bay, row)
                            if h >= bi.tiers: continue
                            ri = 0
                            top_seq = NEVER_RETRIEVED
                            for tier in range(1, h + 1):
                                bc = yard_sim.get_container_at(bn, bay, row, tier)
                                if bc:
                                    bs = seq_work.get(bc, NEVER_RETRIEVED)
                                    if bs < my_seq: ri += 1
                                    if tier == h: top_seq = bs
                            hot = hot_stacks.get((bn, bay, row), 0)
                            sg = 0.0 if h == 0 else (top_seq - my_seq if top_seq >= my_seq else float("inf"))
                            key = (ri, hot, sg, h)
                            if key < best_key:
                                best_key = key
                                best_pos = Position(bn, bay, row, h + 1)
                                if ri == 0 and hot == 0 and h == 0: break
                        else: continue
                        break
                if not best_pos: best_pos = greedy_fallback(yard_sim)
                yard_sim.place_container(container, best_pos)
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if not pos: continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    sk = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[sk] = reshuffle_stacks.get(sk, 0) + len(above)
                    temp = []
                    for c in reversed(above):
                        info = yard_sim.get_container_info(c)
                        rp = yard_sim.remove_container(c)
                        if rp and info: temp.append((c, info))
                    yard_sim.remove_container(event.container_id)
                    for c, cont in reversed(temp):
                        rp = find_reshuffle_pos(yard_sim, pos.block)
                        if rp:
                            yard_sim.place_container(cont, rp)
                            dk = (rp.block, rp.bay, rp.row)
                            reshuffle_dest_stacks[dk] = reshuffle_dest_stacks.get(dk, 0) + 1
                else:
                    yard_sim.remove_container(event.container_id)
        hot_stacks = dict(hot_stacks_base)
        for sk, c in reshuffle_stacks.items(): hot_stacks[sk] = hot_stacks.get(sk, 0) + c
        for sk, c in reshuffle_dest_stacks.items(): hot_stacks[sk] = hot_stacks.get(sk, 0) + c

    # Detailed analysis
    print("\nRunning detailed cascade analysis...")
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    seq_work = dict(seq_map)
    
    cascade_details = []
    
    for event in parsed_events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            cid = event.container_id
            eid = event.event_id
            if eid in placement_seq: seq_work[cid] = placement_seq[eid]
            elif cid not in seq_work: seq_work[cid] = NEVER_RETRIEVED
            my_seq = seq_work.get(cid, NEVER_RETRIEVED)
            best_pos = None
            best_key = (999, 999, float("inf"), 999)
            for bn, bi in yard.blocks.items():
                for bay in range(1, bi.bays + 1):
                    for row in range(1, bi.rows + 1):
                        h = yard.get_stack_height(bn, bay, row)
                        if h >= bi.tiers: continue
                        ri = 0
                        top_seq = NEVER_RETRIEVED
                        for tier in range(1, h + 1):
                            bc = yard.get_container_at(bn, bay, row, tier)
                            if bc:
                                bs = seq_work.get(bc, NEVER_RETRIEVED)
                                if bs < my_seq: ri += 1
                                if tier == h: top_seq = bs
                        hot = hot_stacks.get((bn, bay, row), 0)
                        sg = 0.0 if h == 0 else (top_seq - my_seq if top_seq >= my_seq else float("inf"))
                        key = (ri, hot, sg, h)
                        if key < best_key:
                            best_key = key
                            best_pos = Position(bn, bay, row, h + 1)
                            if ri == 0 and hot == 0 and h == 0: break
                    else: continue
                    break
            if not best_pos: best_pos = greedy_fallback(yard)
            yard.place_container(container, best_pos)
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if not pos: continue
            above = yard.get_containers_above(event.container_id)
            if above:
                temp = []
                for c in reversed(above):
                    info = yard.get_container_info(c)
                    rp = yard.remove_container(c)
                    if rp and info: temp.append((c, info))
                yard.remove_container(event.container_id)
                
                for cid, cont in reversed(temp):
                    cid_seq = seq_work.get(cid, NEVER_RETRIEVED)
                    chosen_pos, candidates = find_reshuffle_pos_with_analysis(
                        yard, pos.block, cid_seq, seq_work)
                    
                    if chosen_pos and candidates:
                        chosen_cand = candidates[0]
                        if chosen_cand['ri'] > 0:
                            # Find first RI=0 candidate
                            ri0_cands = [c for c in candidates if c['ri'] == 0]
                            if ri0_cands:
                                first_ri0 = ri0_cands[0]
                                # How many candidates before the first RI=0?
                                idx_ri0 = candidates.index(first_ri0)
                                cascade_details.append({
                                    'block': pos.block,
                                    'chosen_bay': chosen_cand['bay'],
                                    'chosen_row': chosen_cand['row'],
                                    'ri0_bay': first_ri0['bay'],
                                    'ri0_row': first_ri0['row'],
                                    'num_at_min_h': len(candidates),
                                    'num_ri_gt0_before': idx_ri0,
                                    'min_h': chosen_cand['h'],
                                })
                        
                        yard.place_container(cont, chosen_pos)
            else:
                yard.remove_container(event.container_id)

    print(f"\nCascade events analyzed: {len(cascade_details)}")
    
    if cascade_details:
        # How many stacks at min height when cascade happens?
        num_at_min_h_dist = defaultdict(int)
        for d in cascade_details:
            num_at_min_h_dist[d['num_at_min_h']] += 1
        print(f"\nNumber of stacks at min height when cascade happens:")
        for n, count in sorted(num_at_min_h_dist.items()):
            print(f"  {n} stacks: {count} times")
        
        # How many RI>0 stacks come before the first RI=0 stack in scan order?
        ri_before_dist = defaultdict(int)
        for d in cascade_details:
            ri_before_dist[d['num_ri_gt0_before']] += 1
        print(f"\nRI>0 stacks before first RI=0 in scan order:")
        for n, count in sorted(ri_before_dist.items()):
            print(f"  {n} RI>0 stacks: {count} times")
        
        # Min height when cascade happens
        h_dist = defaultdict(int)
        for d in cascade_details:
            h_dist[d['min_h']] += 1
        print(f"\nMin stack height when cascade happens:")
        for h, count in sorted(h_dist.items()):
            print(f"  h={h}: {count} times")
        
        # Show first few examples
        print(f"\nFirst 10 cascade examples:")
        for d in cascade_details[:10]:
            print(f"  Block {d['block']}: "
                  f"chosen=({d['chosen_bay']},{d['chosen_row']}) RI>0, "
                  f"RI=0 at ({d['ri0_bay']},{d['ri0_row']}), "
                  f"{d['num_at_min_h']} stacks at h={d['min_h']}, "
                  f"{d['num_ri_gt0_before']} RI>0 before RI=0")
        
        # KEY INSIGHT: How to fix?
        # If we could make the RI>0 stack taller by 1 (place something on it),
        # or make the RI=0 stack shorter by 1, the simulator would pick RI=0.
        # Strategy: place containers on the CHOSEN (RI>0) stacks to make them taller,
        # or avoid placing on the RI=0 stacks to keep them at min height.
        
        # But: can we predict which stacks will be the problematic ones?
        # Count how often each stack position is the "chosen" (bad) position
        bad_stacks = defaultdict(int)
        good_stacks = defaultdict(int)
        for d in cascade_details:
            bad_stacks[(d['block'], d['chosen_bay'], d['chosen_row'])] += 1
            good_stacks[(d['block'], d['ri0_bay'], d['ri0_row'])] += 1
        
        print(f"\nTop 10 'bad' stacks (RI>0, chosen by simulator):")
        for sk, count in sorted(bad_stacks.items(), key=lambda x: -x[1])[:10]:
            print(f"  {sk}: {count} times")
        
        print(f"\nTop 10 'good' stacks (RI=0, should have been chosen):")
        for sk, count in sorted(good_stacks.items(), key=lambda x: -x[1])[:10]:
            print(f"  {sk}: {count} times")


if __name__ == "__main__":
    main()
