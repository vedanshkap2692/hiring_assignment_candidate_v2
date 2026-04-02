"""
Analyze the 224 re-reshuffled containers:
- Where do they land after first reshuffle?
- What stack properties make them get reshuffled again?
- Can we influence this by manipulating block height profiles?

Key idea: The simulator places reshuffled containers on the SHORTEST
stack in the block. If we keep certain "safe" stacks empty/short,
reshuffled containers will land there and (ideally) not block anyone.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy, NEVER_RETRIEVED


def analyze(split="train"):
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

    # Track our placements per block: how many stacks are we using in each block?
    our_placements_per_block = defaultdict(int)
    our_stacks_per_block = defaultdict(set)
    
    # Track the reshuffle destination heights at time of reshuffle
    reshuffle_dest_heights = []
    # Track re-reshuffles
    reshuffled_containers = {}  # cid -> list of events
    
    total_reshuffles = 0
    
    # First, let's understand our placement density per block
    placement_events = [e for e in events_data if e["type"] in ("DISCHARGE", "TRUCK_RECV")]
    retrieval_events = [e for e in events_data if e["type"] in ("LOAD", "TRUCK_DLVR")]
    
    print(f"Total placement events: {len(placement_events)}")
    print(f"Total retrieval events: {len(retrieval_events)}")
    
    # Simulate and track everything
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
            our_placements_per_block[position.block] += 1
            our_stacks_per_block[position.block].add((position.bay, position.row))
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            if above:
                block = pos.block
                bi = yard.blocks[block]
                
                # Record each reshuffle destination
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info, removed_pos))
                yard.remove_container(event.container_id)
                
                for cid, cont, from_pos in reversed(temp_containers):
                    # Find where simulator would put this
                    best_pos = None
                    best_height = bi.tiers + 1
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard.get_stack_height(block, bay, row)
                            if h < bi.tiers and h < best_height:
                                best_height = h
                                best_pos = Position(block, bay, row, h + 1)
                    
                    if best_pos:
                        yard.place_container(cont, best_pos)
                        reshuffle_dest_heights.append(best_height)
                        total_reshuffles += 1
                        
                        if cid not in reshuffled_containers:
                            reshuffled_containers[cid] = []
                        reshuffled_containers[cid].append({
                            "from": (from_pos.block, from_pos.bay, from_pos.row),
                            "to": (best_pos.block, best_pos.bay, best_pos.row),
                            "dest_height_before": best_height,
                        })
            else:
                yard.remove_container(event.container_id)
    
    print(f"\nTotal reshuffles: {total_reshuffles}")
    
    # Our placement density
    print("\nOur placement density per block:")
    for block in sorted(our_placements_per_block.keys()):
        bi = yard.blocks[block]
        total_stacks = bi.bays * bi.rows
        stacks_used = len(our_stacks_per_block[block])
        print(f"  {block}: {our_placements_per_block[block]} placements, "
              f"{stacks_used}/{total_stacks} stacks used")
    
    # Reshuffle destination heights
    print("\nReshuffle destination stack heights (before landing):")
    height_dist = defaultdict(int)
    for h in reshuffle_dest_heights:
        height_dist[h] += 1
    for h in sorted(height_dist.keys()):
        print(f"  height={h}: {height_dist[h]} reshuffles")
    
    # Re-reshuffled containers
    re_reshuffled = {cid: h for cid, h in reshuffled_containers.items() if len(h) > 1}
    print(f"\nRe-reshuffled containers: {len(re_reshuffled)}")
    print(f"Extra reshuffles from re-reshuffling: {sum(len(h)-1 for h in re_reshuffled.values())}")
    
    # Key question: At the time of reshuffle, what is the MINIMUM stack
    # height in the block? If it's 0, there's an empty stack available.
    print("\nAnalyzing whether empty stacks are available during reshuffles...")
    
    # Re-run to check min heights at reshuffle time
    yard2 = YardState(yard_layout)
    yard2.load_initial_state(initial_state)
    strategy2 = SmartStackStrategy()
    strategy2.initialize(yard_layout, initial_state)
    
    reshuffles_with_empty_dest = 0
    reshuffles_without_empty_dest = 0
    min_heights_at_reshuffle = []
    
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
            position = strategy2.place_container(yard2, event)
            yard2.place_container(container, position)
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard2.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard2.get_containers_above(event.container_id)
            if above:
                block = pos.block
                bi = yard2.blocks[block]
                
                # Check min height in block (excluding the stack being retrieved from)
                min_h = bi.tiers + 1
                for bay in range(1, bi.bays + 1):
                    for row in range(1, bi.rows + 1):
                        h = yard2.get_stack_height(block, bay, row)
                        if h < bi.tiers:
                            min_h = min(min_h, h)
                
                if min_h == 0:
                    reshuffles_with_empty_dest += len(above)
                else:
                    reshuffles_without_empty_dest += len(above)
                min_heights_at_reshuffle.append((min_h, len(above)))
                
                # Do the actual reshuffle
                temp_containers = []
                for cid in reversed(above):
                    info = yard2.get_container_info(cid)
                    removed_pos = yard2.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard2.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    reposition = _find_reshuffle_pos(yard2, block)
                    if reposition:
                        yard2.place_container(cont, reposition)
            else:
                yard2.remove_container(event.container_id)
    
    print(f"Reshuffles landing on empty stacks: {reshuffles_with_empty_dest}")
    print(f"Reshuffles NOT landing on empty stacks: {reshuffles_without_empty_dest}")
    
    min_h_dist = defaultdict(int)
    for min_h, count in min_heights_at_reshuffle:
        min_h_dist[min_h] += count
    print("\nMin block height at reshuffle time (reshuffles count):")
    for h in sorted(min_h_dist.keys()):
        print(f"  min_height={h}: {min_h_dist[h]} reshuffles")

    # What if we reserved some stacks per block? How many stacks do blocks have?
    print("\nBlock dimensions:")
    for block in sorted(yard.blocks.keys()):
        bi = yard.blocks[block]
        print(f"  {block}: {bi.bays} bays × {bi.rows} rows = {bi.bays * bi.rows} stacks, "
              f"capacity={bi.bays * bi.rows * bi.tiers}")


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
    analyze(split)
