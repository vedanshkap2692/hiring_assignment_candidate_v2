"""
Investigate the ghost container "" that causes 196 reshuffles on test.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy


def investigate_ghost(split="test"):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", split)
    os.environ["DATA_DIR"] = data_dir

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]

    # Check if "" appears in initial state
    for entry in initial_state.get("containers", []):
        if entry["container_id"] == "":
            print(f"FOUND empty CID in initial state: {entry}")
    
    # Check if "" appears in events
    for ev in events_data:
        if ev["container_id"] == "":
            print(f"FOUND empty CID in events: {ev}")
    
    # Check the yard_state handling of empty container IDs
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    # Check for empty strings in the grid
    empty_count = 0
    for block_name, bi in yard.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                stack = yard._grid[block_name][bay][row]
                for tier_idx, cid in enumerate(stack):
                    if cid == "":
                        empty_count += 1
                        if empty_count <= 10:
                            print(f"  Empty CID at ({block_name},{bay},{row},t{tier_idx+1})")
    
    print(f"\nTotal empty CID entries in grid: {empty_count}")
    
    # Check: does the empty CID appear in _containers?
    if "" in yard._containers:
        pos, cont = yard._containers[""]
        print(f"\nEmpty CID in _containers: pos=({pos.block},{pos.bay},{pos.row},t{pos.tier})")
    else:
        print("\nEmpty CID NOT in _containers dict")
    
    # Now run simulation to see what happens with the ghost
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)
    
    yard2 = YardState(yard_layout)
    yard2.load_initial_state(initial_state)
    
    ghost_reshuffles = 0
    event_count = 0
    
    for event_dict in events_data:
        event_count += 1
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
            position = strategy.place_container(yard2, event)
            yard2.place_container(container, position)
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard2.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard2.get_containers_above(event.container_id)
            
            if above and "" in above:
                ghost_reshuffles += 1
                if ghost_reshuffles <= 5:
                    print(f"\n  Ghost reshuffle #{ghost_reshuffles} at event {event_count}:")
                    print(f"    Target: {event.container_id} at ({pos.block},{pos.bay},{pos.row},t{pos.tier})")
                    print(f"    Above: {above}")
                    # Show the full stack
                    stack = yard2._grid[pos.block][pos.bay][pos.row]
                    print(f"    Full stack: {stack}")
            
            if above:
                block = pos.block
                temp_containers = []
                for cid in reversed(above):
                    info = yard2.get_container_info(cid)
                    removed_pos = yard2.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard2.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    bi = yard2.blocks.get(block)
                    best_pos, best_h = None, bi.tiers + 1
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard2.get_stack_height(block, bay, row)
                            if h < bi.tiers and h < best_h:
                                best_h = h
                                best_pos = Position(block, bay, row, h + 1)
                    if best_pos:
                        yard2.place_container(cont, best_pos)
            else:
                yard2.remove_container(event.container_id)
    
    print(f"\nTotal ghost reshuffles: {ghost_reshuffles}")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    investigate_ghost(split)
