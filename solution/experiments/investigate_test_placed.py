"""
Investigate the ONE placed container on test data that is involved
in 196 reshuffles. Find out what it is and where it's placed.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy


def investigate(split="test"):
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

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    initial_containers = set(e["container_id"] for e in initial_state.get("containers", []))
    placed_by_strategy = set()
    
    # Track which placed containers get reshuffled
    placed_reshuffle_count = defaultdict(int)
    placed_reshuffle_detail = defaultdict(list)
    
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
            position = strategy.place_container(yard, event)
            yard.place_container(container, position)
            placed_by_strategy.add(event.container_id)
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            
            if above:
                block = pos.block
                
                for cid in above:
                    if cid in placed_by_strategy:
                        placed_reshuffle_count[cid] += 1
                        placed_reshuffle_detail[cid].append({
                            "target": event.container_id,
                            "target_pos": (pos.block, pos.bay, pos.row, pos.tier),
                            "target_seq": strategy._seq.get(event.container_id, "N/A"),
                            "blocker_pos": yard.get_container_position(cid),
                            "blocker_seq": strategy._seq.get(cid, "N/A"),
                        })
                
                # Do retrieval
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    bi = yard.blocks.get(block)
                    best_pos, best_h = None, bi.tiers + 1
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard.get_stack_height(block, bay, row)
                            if h < bi.tiers and h < best_h:
                                best_h = h
                                best_pos = Position(block, bay, row, h + 1)
                    if best_pos:
                        yard.place_container(cont, best_pos)
            else:
                yard.remove_container(event.container_id)
    
    print(f"Total reshuffles: {total_reshuffles}")
    print(f"\nPlaced containers involved in reshuffles:")
    
    for cid, count in sorted(placed_reshuffle_count.items(), key=lambda x: -x[1]):
        seq = strategy._seq.get(cid, "N/A")
        print(f"\n  {cid}: reshuffled {count} times, seq={seq}")
        
        # Show first 5 details
        for i, d in enumerate(placed_reshuffle_detail[cid][:5]):
            print(f"    [{i}] Blocked retrieval of {d['target']} "
                  f"at {d['target_pos']} (seq={d['target_seq']})")
            bp = d['blocker_pos']
            if bp:
                print(f"        Blocker at ({bp.block},{bp.bay},{bp.row},t{bp.tier})")
        
        if count > 5:
            print(f"    ... and {count - 5} more")
    
    # Show the placement event for the problematic containers
    print("\n--- Placement details for problematic containers ---")
    for cid in sorted(placed_reshuffle_count.keys(), key=lambda c: -placed_reshuffle_count[c])[:5]:
        # Find the placement event
        for ev in events_data:
            if ev["container_id"] == cid and ev["type"] in ("DISCHARGE", "TRUCK_RECV"):
                presim_pos = strategy._presim_decisions.get(ev["event_id"])
                ps = strategy._placement_seq.get(ev["event_id"], "N/A")
                print(f"  {cid}: event={ev['event_id']}, placement_seq={ps}")
                if presim_pos:
                    print(f"    presim_pos: ({presim_pos.block},{presim_pos.bay},{presim_pos.row},t{presim_pos.tier})")
                break


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    investigate(split)
