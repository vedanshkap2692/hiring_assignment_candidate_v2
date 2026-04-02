"""
Count exact ghost reshuffles on test data — how many of the 2,025
reshuffles are phantom "" entries?
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy


def count_ghost_reshuffles(split="test"):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", split)
    os.environ["DATA_DIR"] = data_dir

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]

    # Check train too
    train_dir = os.path.join(base, "data", "train")
    with open(os.path.join(train_dir, "initial_state.json")) as f:
        train_initial = json.load(f)
    
    # Count empty CIDs in train initial state
    train_yard = YardState(yard_layout)
    train_yard.load_initial_state(train_initial)
    train_empty = 0
    for block_name, bi in train_yard.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                for cid in train_yard._grid[block_name][bay][row]:
                    if cid == "":
                        train_empty += 1
    print(f"Train initial state: {train_empty} empty CID entries")
    
    # Count empty CIDs in test initial state
    test_yard = YardState(yard_layout)
    test_yard.load_initial_state(initial_state)
    test_empty = 0
    for block_name, bi in test_yard.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                for cid in test_yard._grid[block_name][bay][row]:
                    if cid == "":
                        test_empty += 1
    print(f"Test initial state: {test_empty} empty CID entries")
    
    # Now simulate test and count ghost reshuffles precisely
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)
    
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    total_reshuffles = 0
    ghost_reshuffles = 0
    real_reshuffles = 0
    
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
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            
            for cid in above:
                if cid == "":
                    ghost_reshuffles += 1
                else:
                    real_reshuffles += 1
            
            if above:
                block = pos.block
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
    
    print(f"\nTest simulation results:")
    print(f"  Total reshuffles (as counted by simulator): {total_reshuffles}")
    print(f"  Ghost reshuffles (empty CID ''): {ghost_reshuffles}")
    print(f"  Real reshuffles: {real_reshuffles}")
    print(f"  If ghost were eliminated: {real_reshuffles}")
    
    # Also: check the initial state for sparse tiers
    sparse_count = 0
    for entry in initial_state.get("containers", []):
        p = entry["position"]
        if p["tier"] > 1:
            # Check if tier below exists
            stack = test_yard._grid[p["block"]][p["bay"]][p["row"]]
            for t in range(1, p["tier"]):
                if t <= len(stack) and stack[t-1] == "":
                    sparse_count += 1
                    break
    print(f"\nContainers with sparse tier gaps below: {sparse_count}")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    count_ghost_reshuffles(split)
