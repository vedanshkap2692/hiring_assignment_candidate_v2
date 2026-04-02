"""
Experiment: Try different hot-stack scoring variants.

Current: hot = inversion_count
Try:
  A. hot = inversion_count * urgency_weight (earlier inversions penalized more)
  B. hot = sum of blocking heights (how many containers above each inverted target)
  C. hot = inversion_count but only for inversions happening within next N retrievals
  D. hot penalty decays over time (remove stacks from hot set after their inversions resolve)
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
from src.placement_interface import PlacementStrategy

NEVER_RETRIEVED = float("inf")


def build_seq_maps(events_data, initial_state):
    """Build sequence maps (same logic as strategy)."""
    retrieval_queues = {}
    retrieval_seq = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    consumed = {}
    placement_seq = {}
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

    return seq_map, placement_seq


def compute_hot_stacks_variant(initial_state, seq_map, variant="count"):
    """Compute hot stacks with different scoring variants."""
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

        if variant == "count":
            # Original: count of inversions
            inv_count = 0
            for i in range(len(seqs)):
                if seqs[i] == NEVER_RETRIEVED:
                    continue
                for j in range(i + 1, len(seqs)):
                    if seqs[j] > seqs[i]:
                        inv_count += 1
            if inv_count > 0:
                hot_stacks[stack_key] = inv_count

        elif variant == "blocking_height":
            # Sum of blocking heights: for each container that needs retrieval,
            # how many containers are above it?
            score = 0
            for i in range(len(seqs)):
                if seqs[i] == NEVER_RETRIEVED:
                    continue
                above = sum(1 for j in range(i+1, len(seqs)) if seqs[j] > seqs[i])
                score += above
            if score > 0:
                hot_stacks[stack_key] = score

        elif variant == "urgency_weighted":
            # Weight inversions by urgency (earlier inversions weighted more)
            max_seq = max(s for s in seqs if s != NEVER_RETRIEVED) if any(s != NEVER_RETRIEVED for s in seqs) else 1
            score = 0.0
            for i in range(len(seqs)):
                if seqs[i] == NEVER_RETRIEVED:
                    continue
                for j in range(i + 1, len(seqs)):
                    if seqs[j] > seqs[i]:
                        # Weight: earlier target = higher weight
                        weight = 1.0 + (max_seq - seqs[i]) / max(max_seq, 1)
                        score += weight
            if score > 0:
                hot_stacks[stack_key] = int(score)

        elif variant == "early_only":
            # Only count inversions where the target is in the first half of retrievals
            total_retrievals = max(s for s in seqs if s != NEVER_RETRIEVED) if any(s != NEVER_RETRIEVED for s in seqs) else 1
            cutoff = total_retrievals * 0.5
            inv_count = 0
            for i in range(len(seqs)):
                if seqs[i] == NEVER_RETRIEVED or seqs[i] > cutoff:
                    continue
                for j in range(i + 1, len(seqs)):
                    if seqs[j] > seqs[i]:
                        inv_count += 1
            if inv_count > 0:
                hot_stacks[stack_key] = inv_count

        elif variant == "max_blocking":
            # Maximum number of containers blocking ANY single target
            max_block = 0
            for i in range(len(seqs)):
                if seqs[i] == NEVER_RETRIEVED:
                    continue
                above = sum(1 for j in range(i+1, len(seqs)) if seqs[j] > seqs[i])
                max_block = max(max_block, above)
            if max_block > 0:
                hot_stacks[stack_key] = max_block

    return hot_stacks


def run_with_hot_stacks(yard_layout, initial_state, events, seq_map, placement_seq, hot_stacks):
    """Run simulation with given hot_stacks map, return total reshuffles."""
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    local_seq = dict(seq_map)
    total_reshuffles = 0
    total_retrievals = 0

    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            eid = event.event_id
            if eid in placement_seq:
                local_seq[event.container_id] = placement_seq[eid]
            elif event.container_id not in local_seq:
                local_seq[event.container_id] = NEVER_RETRIEVED

            my_seq = local_seq.get(event.container_id, NEVER_RETRIEVED)
            position = compute_placement(yard, event.container_id, my_seq, local_seq, hot_stacks)
            yard.place_container(container, position)

        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles += reshuffles

            if above:
                do_retrieval(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)

    return total_reshuffles, total_retrievals


def compute_placement(yard, cid, my_seq, seq_map, hot_stacks):
    """Compute placement using (ri, hot, seq_gap, height) key."""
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

    if best_pos is None:
        # Fallback
        for block_name, bi in yard.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard.get_stack_height(block_name, bay, row)
                    if h < bi.tiers:
                        return Position(block_name, bay, row, h + 1)
    return best_pos


def do_retrieval(yard, target_id, above, block):
    temp_containers = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        removed_pos = yard.remove_container(cid)
        if removed_pos and info:
            temp_containers.append((cid, info))
    yard.remove_container(target_id)
    for cid, cont in reversed(temp_containers):
        reposition = find_reshuffle_position(yard, block)
        if reposition:
            yard.place_container(cont, reposition)


def find_reshuffle_position(yard, block):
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


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")
    events_path = os.path.join(data_dir, "events.jsonl")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)

    with open(events_path) as f:
        events_data = [json.loads(line) for line in f]

    events = read_events(events_path)
    seq_map, placement_seq = build_seq_maps(events_data, initial_state)

    variants = ["count", "blocking_height", "urgency_weighted", "early_only", "max_blocking"]

    print(f"=== Hot-Stack Variants: {data_dir} ===\n")
    for variant in variants:
        hot_stacks = compute_hot_stacks_variant(initial_state, seq_map, variant)
        reshuffles, retrievals = run_with_hot_stacks(
            yard_layout, initial_state, events, seq_map, placement_seq, hot_stacks)
        rr = reshuffles / retrievals
        score = 30.0 * (0.80 - rr) / 0.70 + 10.0 if rr < 0.80 else 10.0
        print(f"  {variant:20s}: {reshuffles:5d} reshuffles, R/R={rr:.4f}, Score={score:.1f}/40  (hot_stacks={len(hot_stacks)})")

    # Also try: NO hot stacks at all (baseline for comparison)
    reshuffles, retrievals = run_with_hot_stacks(
        yard_layout, initial_state, events, seq_map, placement_seq, {})
    rr = reshuffles / retrievals
    score = 30.0 * (0.80 - rr) / 0.70 + 10.0 if rr < 0.80 else 10.0
    print(f"  {'no_hot':20s}: {reshuffles:5d} reshuffles, R/R={rr:.4f}, Score={score:.1f}/40")


if __name__ == "__main__":
    main()
