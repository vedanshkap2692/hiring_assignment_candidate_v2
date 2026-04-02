"""Test: how many pre-sim iterations are optimal?"""
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Event as EvModel, Position
from src.yard_state import YardState
from src.event_reader import read_events

NEVER_RETRIEVED = float("inf")


def test_iterations(data_dir, n_iters):
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)

    os.environ["DATA_DIR"] = data_dir

    from solution.strategy import SmartStackStrategy
    strategy = SmartStackStrategy()

    # Manually do initialization WITHOUT pre-sim, then manually pre-sim
    events_data = strategy._load_events()

    # Build seq data (copy from strategy.initialize)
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
    for ev in events_data:
        cid = ev["container_id"]
        etype = ev.get("type", "")
        if etype in ("LOAD", "TRUCK_DLVR"):
            consumed[cid] = consumed.get(cid, 0) + 1
        elif etype in ("DISCHARGE", "TRUCK_RECV"):
            n_consumed = consumed.get(cid, 0)
            seqs = retrieval_queues.get(cid, [])
            if n_consumed < len(seqs):
                strategy._placement_seq[ev["event_id"]] = seqs[n_consumed]
            else:
                strategy._placement_seq[ev["event_id"]] = NEVER_RETRIEVED

    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        strategy._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    strategy._compute_hot_stacks(yard_layout, initial_state)

    # Parse events
    parsed_events = []
    for ev in events_data:
        parsed_events.append(EvModel(
            event_id=ev["event_id"], timestamp=ev.get("timestamp", ""),
            type=ev["type"], container_id=ev["container_id"],
            size=ev.get("size", 20), weight_class=ev.get("weight_class", "MEDIUM"),
            vessel_id=ev.get("vessel_id", ""), port_of_discharge=ev.get("port_of_discharge", ""),
            departure_time=ev.get("departure_time", ""),
        ))

    base_hot = dict(strategy._hot_stacks)

    for iteration in range(n_iters):
        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        reshuffle_stacks = {}
        total_r = 0

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                container = event.to_container()
                position = strategy._compute_placement(yard_sim, event)
                yard_sim.place_container(container, position)
                if iteration == n_iters - 1:
                    strategy._presim_decisions[event.event_id] = position
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    total_r += len(above)
                    stack_key = (pos.block, pos.bay, pos.row)
                    reshuffle_stacks[stack_key] = reshuffle_stacks.get(stack_key, 0) + len(above)
                    strategy._do_retrieval_sim(yard_sim, event.container_id, above, pos.block)
                else:
                    yard_sim.remove_container(event.container_id)

        strategy._hot_stacks = dict(base_hot)
        for sk, c in reshuffle_stacks.items():
            strategy._hot_stacks[sk] = strategy._hot_stacks.get(sk, 0) + c

        print(f"  Iter {iteration}: reshuffles={total_r}")

    # Restore initial seq
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        strategy._seq[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    # Final evaluation
    events = read_events(os.path.join(data_dir, "events.jsonl"))
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    total_reshuffles = 0
    total_retrievals = 0

    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            position = strategy.place_container(yard, event)
            yard.place_container(container, position)
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                _do_retrieval(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)
            strategy.on_container_retrieved(event.container_id, pos, len(above))

    print(f"  Final ({n_iters} iters): R/R = {total_reshuffles/total_retrievals:.4f} ({total_reshuffles}/{total_retrievals})")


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
    for n in [1, 2, 3, 4, 5]:
        print(f"\n=== {n} iterations ===")
        test_iterations(data_dir, n)
