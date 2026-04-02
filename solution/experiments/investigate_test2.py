"""
Better investigation: track ALL reshuffles on test, checking origin carefully.
A container "placed by strategy" is one whose container_id appeared in a 
DISCHARGE/TRUCK_RECV event. But it might also appear in the initial state
if it was retrieved and re-placed.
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
    
    # Track: when was each container LAST placed by strategy vs simulator
    # "strategy" = placed via DISCHARGE/TRUCK_RECV
    # "simulator" = placed via reshuffle 
    # "initial" = initial state
    last_placed_by = {}
    for cid in initial_containers:
        last_placed_by[cid] = "initial"
    
    # Track which containers cause reshuffles
    reshuffle_by_origin = defaultdict(int)  # origin -> count
    blocker_ids = defaultdict(int)
    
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
            last_placed_by[event.container_id] = "strategy"
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            
            if above:
                block = pos.block
                
                for cid in above:
                    origin = last_placed_by.get(cid, "unknown")
                    reshuffle_by_origin[origin] += 1
                    blocker_ids[cid] += 1
                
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
                        last_placed_by[cid] = "simulator"
            else:
                yard.remove_container(event.container_id)
    
    print(f"Total reshuffles: {total_reshuffles}")
    print(f"\nReshuffles by origin of blocking container:")
    for origin, count in sorted(reshuffle_by_origin.items()):
        print(f"  {origin}: {count}")
    
    # Top blockers
    print(f"\nTop 20 most-reshuffled containers:")
    for cid, count in sorted(blocker_ids.items(), key=lambda x: -x[1])[:20]:
        origin = last_placed_by.get(cid, "unknown")
        seq = strategy._seq.get(cid, "N/A")
        print(f"  {cid}: reshuffled {count} times, last_placed_by={origin}, seq={seq}")
    
    # Count containers by origin that get reshuffled
    reshuffled_containers_by_origin = defaultdict(set)
    for cid in blocker_ids:
        origin = last_placed_by.get(cid, "unknown")
        # But what was their ORIGINAL origin (before any reshuffle)?
        if cid in initial_containers:
            reshuffled_containers_by_origin["initial"].add(cid)
        else:
            reshuffled_containers_by_origin["strategy_placed"].add(cid)
    
    print(f"\nReshuffled containers by ORIGINAL origin:")
    for origin, cids in reshuffled_containers_by_origin.items():
        print(f"  {origin}: {len(cids)} unique containers, "
              f"total reshuffles: {sum(blocker_ids[c] for c in cids)}")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    investigate(split)
