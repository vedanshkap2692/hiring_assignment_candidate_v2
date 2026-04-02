"""
Check if presim decisions match actual simulation placement.
If they diverge, the hot-stack knowledge is stale.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy


def check_divergence(split="train"):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", split)
    os.environ["DATA_DIR"] = data_dir

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]

    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)

    # Get the presim decisions
    presim_decisions = dict(strategy._presim_decisions)
    print(f"Presim decisions: {len(presim_decisions)}")
    
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    matches = 0
    mismatches = 0
    fallback_live = 0
    mismatch_details = []
    total_reshuffles = 0

    for event_dict in events_data:
        event = Event(
            event_id=event_dict["event_id"],
            timestamp=event_dict.get("timestamp", ""),
            type=event_dict["type"],
            container_id=event_dict["container_id"],
            size=event_dict.get("size", 20),
            weight_class=event_dict.get("weight_class", "MEDIUM"),
            vessel_id=event_dict.get("vessel_id", ""),
            port_of_discharge=event_dict.get("port_of_discharge", ""),
            departure_time=event_dict.get("departure_time", ""),
        )

        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            # Get what strategy actually returns
            actual_pos = strategy.place_container(yard, event)
            
            # Check if it used presim or live computation
            presim_pos = presim_decisions.get(event.event_id)
            if presim_pos:
                if (presim_pos.block == actual_pos.block and
                    presim_pos.bay == actual_pos.bay and
                    presim_pos.row == actual_pos.row):
                    matches += 1
                else:
                    mismatches += 1
                    if len(mismatch_details) < 20:
                        mismatch_details.append({
                            "event_id": event.event_id,
                            "cid": event.container_id,
                            "presim": f"{presim_pos.block}/{presim_pos.bay}/{presim_pos.row}/t{presim_pos.tier}",
                            "actual": f"{actual_pos.block}/{actual_pos.bay}/{actual_pos.row}/t{actual_pos.tier}",
                            "presim_valid": yard.is_position_valid(presim_pos),
                        })
            else:
                fallback_live += 1
            
            yard.place_container(container, actual_pos)

        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    reposition = _find_reshuffle_pos(yard, pos.block)
                    if reposition:
                        yard.place_container(cont, reposition)
            else:
                yard.remove_container(event.container_id)

    print(f"\nPresim matches: {matches}")
    print(f"Presim mismatches (used fallback): {mismatches}")
    print(f"No presim (live computation): {fallback_live}")
    print(f"Total reshuffles: {total_reshuffles}")
    
    if mismatch_details:
        print(f"\nFirst {len(mismatch_details)} mismatches:")
        for d in mismatch_details:
            print(f"  {d['event_id']} ({d['cid']}): presim={d['presim']} "
                  f"actual={d['actual']} presim_valid={d['presim_valid']}")


def _find_reshuffle_pos(yard, block):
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
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    check_divergence(split)
