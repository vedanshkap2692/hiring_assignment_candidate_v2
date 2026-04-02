"""
Targeted analysis: For the 224 re-reshuffled containers on train data,
understand the exact mechanism and whether we can prevent them.

For each re-reshuffled container:
1. What stack does it land on after first reshuffle?
2. What is the height of that stack at that moment?
3. What container below it triggers the second reshuffle?
4. Could a different destination (from different height profile) have avoided it?

Also: Try "anti-hot" approach - for stacks that receive reshuffled containers,
make them HOTTER so we avoid placing there, keeping them shorter, which means
reshuffled containers land lower.
"""
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy, NEVER_RETRIEVED


def analyze_re_reshuffles(split="train"):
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

    # Track reshuffle history
    reshuffle_history = defaultdict(list)  # cid -> [(dest_pos, dest_height, blocking_cid_below)]
    total_reshuffles = 0
    
    # Track which containers were placed on which stack by our strategy
    our_placements = {}  # cid -> Position
    
    event_counter = 0
    for event_dict in events_data:
        event_counter += 1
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
            our_placements[event.container_id] = position
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            if above:
                block = pos.block
                bi = yard.blocks[block]
                total_reshuffles += len(above)
                
                # Do retrieval
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info, removed_pos))
                yard.remove_container(event.container_id)
                
                for cid, cont, from_pos in reversed(temp_containers):
                    # Find where simulator puts it
                    best_pos = None
                    best_height = bi.tiers + 1
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard.get_stack_height(block, bay, row)
                            if h < bi.tiers and h < best_height:
                                best_height = h
                                best_pos = Position(block, bay, row, h + 1)
                    
                    if best_pos:
                        # What's below this container at the dest?
                        dest_stack_contents = []
                        for tier in range(1, best_height + 1):
                            below_cid = yard.get_container_at(block, best_pos.bay, best_pos.row, tier)
                            if below_cid:
                                below_seq = strategy._seq.get(below_cid, NEVER_RETRIEVED)
                                dest_stack_contents.append((below_cid, below_seq))
                        
                        cid_seq = strategy._seq.get(cid, NEVER_RETRIEVED)
                        
                        yard.place_container(cont, best_pos)
                        
                        reshuffle_history[cid].append({
                            "event_idx": event_counter,
                            "from_pos": (from_pos.block, from_pos.bay, from_pos.row),
                            "dest_pos": (block, best_pos.bay, best_pos.row),
                            "dest_height_before": best_height,
                            "cid_seq": cid_seq,
                            "below_contents": dest_stack_contents,
                            "caused_by": event.container_id,
                        })
            else:
                yard.remove_container(event.container_id)
    
    print(f"Total reshuffles: {total_reshuffles}")
    
    # Analyze re-reshuffled containers
    re_reshuffled = {cid: hist for cid, hist in reshuffle_history.items() if len(hist) > 1}
    print(f"\nRe-reshuffled containers: {len(re_reshuffled)}")
    
    # For each re-reshuffled container, understand why the second reshuffle happens
    second_reshuffle_causes = defaultdict(int)
    avoidable_count = 0
    
    for cid, hist in re_reshuffled.items():
        first_reshuffle = hist[0]
        second_reshuffle = hist[1]
        
        # Why was it reshuffled the second time?
        # It was on a stack, and a container below it was retrieved.
        # That means the container below it had a LOWER seq.
        
        # What was the height at the second reshuffle's destination?
        dest_h = second_reshuffle["dest_height_before"]
        second_reshuffle_causes[f"dest_h={dest_h}"] += 1
        
        # Was it placed on an empty stack after the first reshuffle?
        first_dest_h = first_reshuffle["dest_height_before"]
        second_reshuffle_causes[f"first_dest_h={first_dest_h}"] += 1
        
        # Did we place any containers on the same stack as the first reshuffle dest?
        dest_key = first_reshuffle["dest_pos"]
        was_our_placement_on_same_stack = False
        for placed_cid, placed_pos in our_placements.items():
            if (placed_pos.block == dest_key[0] and 
                placed_pos.bay == dest_key[1] and 
                placed_pos.row == dest_key[2]):
                was_our_placement_on_same_stack = True
                break
        
        if was_our_placement_on_same_stack:
            avoidable_count += 1
    
    print(f"\nRe-reshuffles where we placed on same stack: {avoidable_count}")
    print(f"Re-reshuffles where we did NOT place on same stack: {len(re_reshuffled) - avoidable_count}")
    
    print("\nDistribution:")
    for cause, count in sorted(second_reshuffle_causes.items()):
        print(f"  {cause}: {count}")
    
    # Detailed look at first 10 re-reshuffled containers
    print("\n--- First 10 re-reshuffled containers ---")
    for i, (cid, hist) in enumerate(sorted(re_reshuffled.items())[:10]):
        print(f"\n{cid} (seq={strategy._seq.get(cid, 'N/A')}):")
        for j, h in enumerate(hist):
            print(f"  Reshuffle #{j+1} (event {h['event_idx']}):")
            print(f"    From: {h['from_pos']} -> To: {h['dest_pos']}")
            print(f"    Dest height before: {h['dest_height_before']}")
            print(f"    Caused by retrieval of: {h['caused_by']}")
            if h['below_contents']:
                print(f"    Below at dest: {[(c, s) for c, s in h['below_contents']]}")
    
    # Key question: For the 224 second reshuffles, what if the container
    # had been placed on a different stack? Would it have avoided the second reshuffle?
    print("\n--- Could different placement avoid second reshuffle? ---")
    # A container gets reshuffled a second time because a container BELOW it
    # at its current position was retrieved. If it had been placed on an
    # EMPTY stack (h=0), it would only get reshuffled if a container placed
    # AFTER it on the same stack gets retrieved before it.
    # Since the simulator controls where reshuffled containers go, we can't
    # control this directly.
    
    # However: the reshuffled container lands on the SHORTEST stack.
    # If we could make a different stack be the shortest (by not placing on it),
    # the reshuffled container would go there instead.
    # The problem is: we already avoid hot stacks. The dest stacks ARE already
    # the lowest stacks in the block.


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    analyze_re_reshuffles(split)
