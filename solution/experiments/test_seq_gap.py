"""
Test: Different seq_gap formulations.

Current: seq_gap = top_seq - my_seq if top_seq >= my_seq, else inf
This groups containers with similar retrieval times together.

Alternatives:
1. No seq_gap at all (just RI + hot + height)
2. Prefer NEVER_RETRIEVED stacks for NEVER_RETRIEVED containers
3. Absolute difference (not directional)
4. Logarithmic seq_gap (less sensitivity to large gaps)
5. Binary: same group vs different group (vessel-based)
"""
import json
import os
import sys
import time
from typing import Dict, List, Tuple
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")


def run_variant(split, variant, num_iters=3):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", split)

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]

    retrieval_queues: Dict[str, List[int]] = {}
    retrieval_seq = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    placement_seq: Dict[str, float] = {}
    consumed: Dict[str, int] = {}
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

    seq_map: Dict[str, float] = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    pos_map: Dict[Tuple[str, int, int], List[Tuple[int, str]]] = {}
    for entry in initial_state.get("containers", []):
        p = entry["position"]
        key = (p["block"], p["bay"], p["row"])
        if key not in pos_map:
            pos_map[key] = []
        pos_map[key].append((p["tier"], entry["container_id"]))

    base_hot: Dict[Tuple[str, int, int], int] = {}
    for stack_key, tier_cids in pos_map.items():
        tier_cids.sort()
        if len(tier_cids) <= 1:
            continue
        seqs = [seq_map.get(cid, NEVER_RETRIEVED) for _, cid in tier_cids]
        inv_count = sum(
            1 for i in range(len(seqs)) if seqs[i] != NEVER_RETRIEVED
            for j in range(i + 1, len(seqs)) if seqs[j] > seqs[i]
        )
        if inv_count > 0:
            base_hot[stack_key] = inv_count

    parsed_events = []
    for ev in events_data:
        parsed_events.append(Event(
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

    def update_seq(event):
        cid = event.container_id
        eid = event.event_id
        if eid in placement_seq:
            seq_map[cid] = placement_seq[eid]
        elif cid not in seq_map:
            seq_map[cid] = NEVER_RETRIEVED

    def compute_seq_gap(variant, my_seq, top_seq, h):
        if variant == "baseline":
            if h == 0:
                return 0.0
            elif top_seq >= my_seq:
                return top_seq - my_seq
            else:
                return float("inf")
        elif variant == "no_seq_gap":
            return 0.0
        elif variant == "abs_diff":
            if h == 0:
                return 0.0
            elif top_seq == NEVER_RETRIEVED or my_seq == NEVER_RETRIEVED:
                if top_seq == my_seq:
                    return 0.0
                return float("inf")
            else:
                return abs(top_seq - my_seq)
        elif variant == "log_gap":
            if h == 0:
                return 0.0
            elif top_seq >= my_seq:
                return math.log1p(top_seq - my_seq)
            else:
                return float("inf")
        elif variant == "never_cluster":
            # Special: prefer NEVER stacks for NEVER containers
            if my_seq == NEVER_RETRIEVED:
                if h == 0:
                    return 0.0
                elif top_seq == NEVER_RETRIEVED:
                    return 0.0  # Cluster NEVER with NEVER
                else:
                    return 1.0  # Mild penalty for mixing
            else:
                if h == 0:
                    return 0.0
                elif top_seq >= my_seq:
                    return top_seq - my_seq
                else:
                    return float("inf")
        elif variant == "inverse_gap":
            # Prefer stacks where top_seq is CLOSE but higher
            if h == 0:
                return 0.0
            elif top_seq >= my_seq:
                gap = top_seq - my_seq
                if gap == 0:
                    return 0.0
                return gap
            else:
                return float("inf")
        elif variant == "binary_match":
            # Binary: 0 if top_seq > my_seq, 1 otherwise
            if h == 0:
                return 0
            elif top_seq >= my_seq:
                return 0
            else:
                return 1
        return 0.0

    def compute_placement(yard, event, hot_stacks, var):
        update_seq(event)
        cid = event.container_id
        my_seq = seq_map.get(cid, NEVER_RETRIEVED)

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
                    sg = compute_seq_gap(var, my_seq, top_seq, h)

                    key = (ri, hot, sg, h)
                    if key < best_key:
                        best_key = key
                        best_pos = Position(block_name, bay, row, h + 1)
                        if ri == 0 and hot == 0 and h == 0:
                            return best_pos

        return best_pos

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

    def do_retrieval(yard, target_id, above, block, dest_stacks=None):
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
                    dk = (reposition.block, reposition.bay, reposition.row)
                    dest_stacks[dk] = dest_stacks.get(dk, 0) + 1

    # Presim
    start = time.time()
    hot_stacks = dict(base_hot)
    decisions = {}

    for iteration in range(num_iters):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        reshuffle_dest_stacks = {}

        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            seqs = retrieval_queues.get(cid, [])
            seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = compute_placement(yard_sim, event, hot_stacks, variant)
                yard_sim.place_container(container, position)
                if iteration == num_iters - 1:
                    decisions[event.event_id] = position
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    sk = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[sk] = reshuffle_stacks.get(sk, 0) + len(above)
                    do_retrieval(yard_sim, event.container_id, above, pos.block,
                                reshuffle_dest_stacks)
                else:
                    yard_sim.remove_container(event.container_id)

        hot_stacks = dict(base_hot)
        for sk, c in reshuffle_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + c
        for sk, c in reshuffle_dest_stacks.items():
            hot_stacks[sk] = hot_stacks.get(sk, 0) + c

    # Final sim
    yard_final = YardState(yard_layout)
    yard_final.load_initial_state(initial_state)
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    total_reshuffles = 0
    for event in parsed_events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            update_seq(event)
            pos = decisions.get(event.event_id)
            if pos and yard_final.is_position_valid(pos):
                yard_final.place_container(container, pos)
            else:
                pos = compute_placement(yard_final, event, hot_stacks, variant)
                yard_final.place_container(container, pos)
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard_final.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard_final.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                do_retrieval(yard_final, event.container_id, above, pos.block)
            else:
                yard_final.remove_container(event.container_id)

    elapsed = time.time() - start
    return total_reshuffles, elapsed


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    
    print(f"=== Testing seq_gap variants on {split} ===")
    for var in ["baseline", "no_seq_gap", "abs_diff", "log_gap", 
                "never_cluster", "binary_match"]:
        reshuffles, elapsed = run_variant(split, var)
        delta = reshuffles - 1757
        print(f"  {var:20s}: reshuffles={reshuffles} (Δ={delta:+d}), time={elapsed:.1f}s")
