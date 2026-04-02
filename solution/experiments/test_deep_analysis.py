#!/usr/bin/env python3
"""
Deep analysis: for each reshuffle that causes a cascade (RI>0 at destination),
can we have influenced the outcome by placing differently BEFORE?

The key question: when a reshuffled container lands on a stack with RI=1,
is there a shorter or equally-short stack nearby that has RI=0?
If the RI=0 stack was NOT the shortest, it's because we filled it up with placements.
Can we have avoided that?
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


def compute_stack_ri(yard, block, bay, row, container_seq, seq_map):
    """Compute RI if we were to place a container with given seq on this stack."""
    h = yard.get_stack_height(block, bay, row)
    ri = 0
    for tier in range(1, h + 1):
        below_cid = yard.get_container_at(block, bay, row, tier)
        if below_cid:
            below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
            if below_seq < container_seq:
                ri += 1
    return ri


def main():
    print(f"Loading data from {DATA_DIR}...")
    yard_layout, initial_state, events_data = load_data()
    _, placement_seq, seq_map = build_retrieval_data(events_data, initial_state)
    hot_stacks_base = compute_hot_stacks(initial_state, seq_map)
    parsed_events = parse_events(events_data)
    
    # Load hot_stacks from presim (need to do full presim first)
    seq_work = dict(seq_map)
    hot_stacks = dict(hot_stacks_base)
    
    # Do 3-iteration presim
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
                for block_name, bi in yard_sim.blocks.items():
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard_sim.get_stack_height(block_name, bay, row)
                            if h >= bi.tiers:
                                continue
                            ri = 0
                            top_seq = NEVER_RETRIEVED
                            for tier in range(1, h + 1):
                                below_cid = yard_sim.get_container_at(block_name, bay, row, tier)
                                if below_cid:
                                    below_seq = seq_work.get(below_cid, NEVER_RETRIEVED)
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
                                    break
                        else:
                            continue
                        break
                if best_pos is None:
                    best_pos = greedy_fallback(yard_sim)
                yard_sim.place_container(container, best_pos)
                
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    stack_key = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[stack_key] = reshuffle_stacks.get(stack_key, 0) + len(above)
                    
                    temp_containers = []
                    for cid in reversed(above):
                        info = yard_sim.get_container_info(cid)
                        removed_pos = yard_sim.remove_container(cid)
                        if removed_pos and info:
                            temp_containers.append((cid, info))
                    yard_sim.remove_container(event.container_id)
                    for cid, cont in reversed(temp_containers):
                        reposition = find_reshuffle_pos(yard_sim, pos.block)
                        if reposition:
                            yard_sim.place_container(cont, reposition)
                            dest_key = (reposition.block, reposition.bay, reposition.row)
                            reshuffle_dest_stacks[dest_key] = reshuffle_dest_stacks.get(dest_key, 0) + 1
                else:
                    yard_sim.remove_container(event.container_id)

        hot_stacks = dict(hot_stacks_base)
        for sk, count in reshuffle_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count
        for sk, count in reshuffle_dest_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + count

    # Now run the detailed analysis
    print("\n" + "="*70)
    print("DETAILED RESHUFFLE ANALYSIS")
    print("="*70)
    
    # Reset and run with analysis
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    seq_work = dict(seq_map)
    
    total_reshuffles = 0
    total_retrievals = 0
    cascade_analysis = []
    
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
            for block_name, bi in yard.blocks.items():
                for bay in range(1, bi.bays + 1):
                    for row in range(1, bi.rows + 1):
                        h = yard.get_stack_height(block_name, bay, row)
                        if h >= bi.tiers:
                            continue
                        ri = 0
                        top_seq = NEVER_RETRIEVED
                        for tier in range(1, h + 1):
                            below_cid = yard.get_container_at(block_name, bay, row, tier)
                            if below_cid:
                                below_seq = seq_work.get(below_cid, NEVER_RETRIEVED)
                                if below_seq < my_seq:
                                    ri += 1
                                if tier == h:
                                    top_seq = below_seq
                        hot_val = hot_stacks.get((block_name, bay, row), 0)
                        if h == 0:
                            seq_gap = 0.0
                        elif top_seq >= my_seq:
                            seq_gap = top_seq - my_seq
                        else:
                            seq_gap = float("inf")
                        key = (ri, hot_val, seq_gap, h)
                        if key < best_key:
                            best_key = key
                            best_pos = Position(block_name, bay, row, h + 1)
                            if ri == 0 and hot_val == 0 and h == 0:
                                break
                    else:
                        continue
                    break
            if best_pos is None:
                best_pos = greedy_fallback(yard)
            yard.place_container(container, best_pos)
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            if above:
                total_reshuffles += len(above)
                src_key = (pos.block, pos.bay, pos.row)
                
                # Analyze each reshuffle
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard.remove_container(event.container_id)
                
                for cid, cont in reversed(temp_containers):
                    reposition = find_reshuffle_pos(yard, pos.block)
                    if reposition:
                        dest_key = (reposition.block, reposition.bay, reposition.row)
                        
                        # Compute RI at destination
                        cid_seq = seq_work.get(cid, NEVER_RETRIEVED)
                        dest_h = yard.get_stack_height(reposition.block, reposition.bay, reposition.row)
                        dest_ri = compute_stack_ri(yard, reposition.block, reposition.bay, reposition.row, cid_seq, seq_work)
                        
                        if dest_ri > 0:
                            # Find: is there an alternative stack in the same block with RI=0?
                            bi = yard.blocks[pos.block]
                            alt_ri0_stacks = 0
                            alt_stacks_same_h = 0
                            min_h_in_block = dest_h
                            for bay in range(1, bi.bays + 1):
                                for row in range(1, bi.rows + 1):
                                    if (pos.block, bay, row) == dest_key:
                                        continue
                                    h = yard.get_stack_height(pos.block, bay, row)
                                    if h < bi.tiers:
                                        if h < min_h_in_block:
                                            min_h_in_block = h
                                        ri = compute_stack_ri(yard, pos.block, bay, row, cid_seq, seq_work)
                                        if ri == 0:
                                            alt_ri0_stacks += 1
                                            if h == dest_h:
                                                alt_stacks_same_h += 1
                            
                            cascade_analysis.append({
                                'src_block': pos.block,
                                'dest_key': dest_key,
                                'dest_h': dest_h,
                                'dest_ri': dest_ri,
                                'min_h_in_block': min_h_in_block,
                                'alt_ri0_stacks': alt_ri0_stacks,
                                'alt_ri0_same_h': alt_stacks_same_h,
                                'cid_seq': cid_seq,
                            })
                        
                        yard.place_container(cont, reposition)
            else:
                yard.remove_container(event.container_id)

    print(f"\nTotal reshuffles: {total_reshuffles}")
    print(f"Total retrievals: {total_retrievals}")
    print(f"R/R: {total_reshuffles/total_retrievals:.4f}")
    print(f"\nCascading reshuffles (RI>0 at dest): {len(cascade_analysis)}")
    
    if cascade_analysis:
        # How many could have been avoided if a different (RI=0) stack was shortest?
        avoidable = sum(1 for c in cascade_analysis if c['alt_ri0_stacks'] > 0)
        same_h_avoidable = sum(1 for c in cascade_analysis if c['alt_ri0_same_h'] > 0)
        
        print(f"  With RI=0 alternative in block: {avoidable} ({100*avoidable/len(cascade_analysis):.1f}%)")
        print(f"  With RI=0 alternative at same height: {same_h_avoidable} ({100*same_h_avoidable/len(cascade_analysis):.1f}%)")
        
        # Of those with alternatives, how much shorter would the RI=0 stack need to be?
        height_diffs = []
        for c in cascade_analysis:
            if c['alt_ri0_stacks'] > 0:
                # The RI>0 stack was chosen because it was shortest.
                # The RI=0 alternatives must be taller.
                # But wait - could we have made them shorter?
                height_diffs.append(c['dest_h'] - c['min_h_in_block'])
        
        if height_diffs:
            print(f"  Dest height vs min height in block:")
            for diff in sorted(set(height_diffs)):
                count = height_diffs.count(diff)
                print(f"    diff={diff}: {count}")
        
        # Per-block analysis
        block_cascades = defaultdict(int)
        block_avoidable = defaultdict(int)
        for c in cascade_analysis:
            block_cascades[c['src_block']] += 1
            if c['alt_ri0_stacks'] > 0:
                block_avoidable[c['src_block']] += 1
        
        print(f"\nPer-block cascade analysis:")
        for block in sorted(block_cascades.keys()):
            total = block_cascades[block]
            avoid = block_avoidable.get(block, 0)
            print(f"  {block}: {total} cascades, {avoid} with RI=0 alt ({100*avoid/total:.0f}%)")


if __name__ == "__main__":
    main()
