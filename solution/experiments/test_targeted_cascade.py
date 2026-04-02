"""
Targeted cascade prevention: For each reshuffle event in the presim,
identify which stack the reshuffled container lands on. Check if there's
a "safer" stack (one where all containers below have seq > reshuffled
container's seq). If so, try to keep THAT stack shorter by placing our
containers on the current shortest stack instead.

The idea: Guide reshuffled containers to safe landing spots by
manipulating relative stack heights.
"""
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")


def run_targeted_cascade(split="train"):
    """Run with targeted cascade prevention."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", split)

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]

    # Build all the lookup tables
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

    def update_seq(event):
        cid = event.container_id
        eid = event.event_id
        if eid in placement_seq:
            seq_map[cid] = placement_seq[eid]
        elif cid not in seq_map:
            seq_map[cid] = NEVER_RETRIEVED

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

    # Phase 1: Standard presim to discover reshuffles
    start = time.time()
    hot_stacks = dict(base_hot)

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
                update_seq(event)
                cid = event.container_id
                my_seq = seq_map.get(cid, NEVER_RETRIEVED)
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
                                    below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                                    if below_seq < my_seq:
                                        ri += 1
                                    if tier == h:
                                        top_seq = below_seq
                            hot = hot_stacks.get((block_name, bay, row), 0)
                            if h == 0:
                                sg = 0.0
                            elif top_seq >= my_seq:
                                sg = top_seq - my_seq
                            else:
                                sg = float("inf")
                            key = (ri, hot, sg, h)
                            if key < best_key:
                                best_key = key
                                best_pos = Position(block_name, bay, row, h + 1)
                                if ri == 0 and hot == 0 and h == 0:
                                    break
                        else:
                            continue
                        break
                yard_sim.place_container(container, best_pos)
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

    # Phase 2: Detailed presim tracking CASCADE events
    # Find all cases where a reshuffled container causes a second reshuffle
    yard_sim2 = YardState(yard_layout)
    yard_sim2.load_initial_state(initial_state)
    
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED
    
    # Track: which containers get reshuffled and where they land
    reshuffled_to: Dict[str, Tuple[str, int, int]] = {}  # cid -> dest stack
    cascade_src_stacks: Set[Tuple[str, int, int]] = set()  # stacks that cause cascades
    cascade_count = 0
    decisions = {}
    
    for event in parsed_events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            update_seq(event)
            cid = event.container_id
            my_seq = seq_map.get(cid, NEVER_RETRIEVED)
            best_pos = None
            best_key = (999, 999, float("inf"), 999)
            for block_name, bi in yard_sim2.blocks.items():
                for bay in range(1, bi.bays + 1):
                    for row in range(1, bi.rows + 1):
                        h = yard_sim2.get_stack_height(block_name, bay, row)
                        if h >= bi.tiers:
                            continue
                        ri = 0
                        top_seq = NEVER_RETRIEVED
                        for tier in range(1, h + 1):
                            below_cid = yard_sim2.get_container_at(block_name, bay, row, tier)
                            if below_cid:
                                below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                                if below_seq < my_seq:
                                    ri += 1
                                if tier == h:
                                    top_seq = below_seq
                        hot = hot_stacks.get((block_name, bay, row), 0)
                        if h == 0:
                            sg = 0.0
                        elif top_seq >= my_seq:
                            sg = top_seq - my_seq
                        else:
                            sg = float("inf")
                        key = (ri, hot, sg, h)
                        if key < best_key:
                            best_key = key
                            best_pos = Position(block_name, bay, row, h + 1)
                            if ri == 0 and hot == 0 and h == 0:
                                break
                    else:
                        continue
                    break
            yard_sim2.place_container(container, best_pos)
            decisions[event.event_id] = best_pos
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard_sim2.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard_sim2.get_containers_above(event.container_id)
            if above:
                block = pos.block
                bi = yard_sim2.blocks[block]
                
                # Check if any container being reshuffled was previously reshuffled
                for cid_above in above:
                    if cid_above in reshuffled_to:
                        cascade_count += 1
                        cascade_src_stacks.add(reshuffled_to[cid_above])
                
                # Do retrieval and track destinations
                temp_containers = []
                for cid in reversed(above):
                    info = yard_sim2.get_container_info(cid)
                    removed_pos = yard_sim2.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard_sim2.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    reposition = find_reshuffle_pos(yard_sim2, block)
                    if reposition:
                        yard_sim2.place_container(cont, reposition)
                        reshuffled_to[cid] = (reposition.block, reposition.bay, reposition.row)
            else:
                yard_sim2.remove_container(event.container_id)
    
    elapsed = time.time() - start
    
    # Count reshuffles from decisions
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
                print(f"WARNING: decision invalid for {event.event_id}")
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
    
    print(f"Split: {split}")
    print(f"Total reshuffles: {total_reshuffles}")
    print(f"Cascade count (re-reshuffles): {cascade_count}")
    print(f"Cascade source stacks: {len(cascade_src_stacks)}")
    print(f"Time: {elapsed:.1f}s")
    
    # Now: For the cascade source stacks, what if we added extra penalty?
    # Or: what if we tried to keep those stacks TALLER?
    print(f"\nCascade source stacks (stacks where reshuffled container later gets reshuffled again):")
    for sk in sorted(list(cascade_src_stacks))[:20]:
        hot_val = hot_stacks.get(sk, 0)
        print(f"  {sk}: hot={hot_val}")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    run_targeted_cascade(split)
