"""
Test different tiebreaker strategies for equal-scored positions.

Currently, ties are broken by scan order (B01→B10, bay 1→N, row 1→N).
This creates a systematic bias toward early bays/rows in early blocks.

Ideas:
1. Randomized tiebreaker
2. Round-robin across blocks
3. Reverse scan order
4. Prefer blocks with most empty stacks
5. Prefer blocks with fewest upcoming reshuffles
6. Shuffle block iteration order
"""
import json
import os
import sys
import time
import random
import hashlib
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")


def build_infrastructure(split):
    """Build all the lookup tables."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", split)

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]

    # Build seq maps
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

    # Initial inversions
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

    # Parse events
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

    return (yard_layout, initial_state, parsed_events, 
            retrieval_queues, placement_seq, seq_map, base_hot)


def run_with_tiebreaker(infra, tiebreaker="baseline", seed=42):
    """Run with different tiebreaker strategies."""
    (yard_layout, initial_state, parsed_events,
     retrieval_queues, placement_seq, seq_map_orig, base_hot) = infra
    
    seq_map = dict(seq_map_orig)
    rng = random.Random(seed)
    
    def update_seq(event):
        cid = event.container_id
        eid = event.event_id
        if eid in placement_seq:
            seq_map[cid] = placement_seq[eid]
        elif cid not in seq_map:
            seq_map[cid] = NEVER_RETRIEVED

    def get_block_order(yard):
        blocks = list(yard.blocks.keys())
        if tiebreaker == "reverse":
            blocks = list(reversed(blocks))
        elif tiebreaker == "random":
            rng.shuffle(blocks)
        elif tiebreaker == "most_empty":
            blocks.sort(key=lambda b: -count_empty(yard, b))
        elif tiebreaker == "least_reshuffle":
            blocks.sort(key=lambda b: hot_stacks_per_block.get(b, 0))
        return blocks

    def count_empty(yard, block):
        bi = yard.blocks[block]
        count = 0
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                if yard.get_stack_height(block, bay, row) == 0:
                    count += 1
        return count

    def compute_placement(yard, event, hot_stacks):
        update_seq(event)
        cid = event.container_id
        my_seq = seq_map.get(cid, NEVER_RETRIEVED)

        best_pos = None
        best_key = (999, 999, float("inf"), 999)
        
        block_order = get_block_order(yard)

        for block_name in block_order:
            bi = yard.blocks[block_name]
            
            if tiebreaker == "reverse_bay":
                bay_range = range(bi.bays, 0, -1)
                row_range = range(bi.rows, 0, -1)
            elif tiebreaker == "center_out":
                mid_bay = bi.bays // 2
                bay_range = sorted(range(1, bi.bays + 1), key=lambda b: abs(b - mid_bay))
                mid_row = bi.rows // 2
                row_range = sorted(range(1, bi.rows + 1), key=lambda r: abs(r - mid_row))
            else:
                bay_range = range(1, bi.bays + 1)
                row_range = range(1, bi.rows + 1)
            
            for bay in bay_range:
                for row in row_range:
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

                    if tiebreaker == "random":
                        # Add small random tiebreaker
                        key = (ri, hot, seq_gap, h, rng.random())
                    else:
                        key = (ri, hot, seq_gap, h)
                    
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
    hot_stacks_per_block: Dict[str, int] = {}
    decisions = {}

    for iteration in range(3):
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
                position = compute_placement(yard_sim, event, hot_stacks)
                yard_sim.place_container(container, position)
                if iteration == 2:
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
        
        hot_stacks_per_block = {}
        for (block, _, _), count in hot_stacks.items():
            hot_stacks_per_block[block] = hot_stacks_per_block.get(block, 0) + count

    # Final simulation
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
                pos = compute_placement(yard_final, event, hot_stacks)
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
    
    print(f"=== Testing tiebreakers on {split} ===")
    infra = build_infrastructure(split)
    
    for tb in ["baseline", "reverse", "reverse_bay", "center_out", "most_empty"]:
        reshuffles, elapsed = run_with_tiebreaker(infra, tiebreaker=tb)
        print(f"  {tb:20s}: reshuffles={reshuffles}, time={elapsed:.1f}s")
    
    # Random with multiple seeds
    print("\n  Random tiebreaker (10 seeds):")
    results = []
    for seed in range(10):
        reshuffles, elapsed = run_with_tiebreaker(infra, tiebreaker="random", seed=seed)
        results.append(reshuffles)
        print(f"    seed={seed}: reshuffles={reshuffles}")
    print(f"  Random: min={min(results)}, max={max(results)}, avg={sum(results)/len(results):.1f}")
