"""
Strategy: Reserve buffer stacks in each block to absorb reshuffled containers.

Idea: By avoiding placing new containers on certain stacks, we keep them
empty as "buffer zones" for the simulator's reshuffle placements. This way,
reshuffled containers land on empty stacks (height=0) instead of height=1+,
reducing the chance of secondary cascades.

Approach: During presim, identify which blocks/times have no empty stacks
when reshuffles occur. Reserve enough stacks to maintain at least N empty
stacks per block at all times.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy, NEVER_RETRIEVED


def count_empty_stacks(yard, block):
    """Count empty stacks in a block."""
    bi = yard.blocks[block]
    count = 0
    for bay in range(1, bi.bays + 1):
        for row in range(1, bi.rows + 1):
            if yard.get_stack_height(block, bay, row) == 0:
                count += 1
    return count


def analyze_buffer_needs(split="train"):
    """Analyze how many buffer stacks we need to keep per block."""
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

    # Initial empty stacks per block
    print("Initial empty stacks per block:")
    for block in sorted(yard.blocks.keys()):
        bi = yard.blocks[block]
        total = bi.bays * bi.rows
        empty = count_empty_stacks(yard, block)
        print(f"  {block}: {empty}/{total} empty ({100*empty/total:.0f}%)")

    # Track min empty stacks over time
    min_empty = {b: count_empty_stacks(yard, b) for b in yard.blocks}
    
    # Track: when do blocks run out of empty stacks?
    block_zero_events = defaultdict(list)  # block -> list of event indices
    
    # Track: max containers in block at any time
    max_containers_in_block = defaultdict(int)
    
    event_idx = 0
    for event_dict in events_data:
        event_idx += 1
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
            
            block = position.block
            empty = count_empty_stacks(yard, block)
            min_empty[block] = min(min_empty[block], empty)
            if empty == 0:
                block_zero_events[block].append(event_idx)
            
            # Track max containers
            occ, _ = yard.get_block_occupancy(block)
            max_containers_in_block[block] = max(max_containers_in_block[block], occ)
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            if above:
                block = pos.block
                
                # Check empty stacks BEFORE reshuffle
                empty_before = count_empty_stacks(yard, block)
                
                # Do retrieval with reshuffle
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    reposition = _find_reshuffle_pos(yard, block)
                    if reposition:
                        yard.place_container(cont, reposition)
            else:
                yard.remove_container(event.container_id)
    
    print("\nMin empty stacks per block during simulation:")
    for block in sorted(min_empty.keys()):
        bi = yard.blocks[block]
        total = bi.bays * bi.rows
        print(f"  {block}: min_empty={min_empty[block]}/{total}, "
              f"max_containers={max_containers_in_block[block]}, "
              f"zero_events={len(block_zero_events[block])}")
    
    print("\nBlocks that ran out of empty stacks:")
    for block in sorted(block_zero_events.keys()):
        events = block_zero_events[block]
        print(f"  {block}: {len(events)} events with 0 empty stacks "
              f"(first at event #{events[0] if events else 'N/A'})")
    
    # Now test: what if we RESERVED N stacks per block?
    # i.e., refuse to place on a stack if it's one of the last N empty ones
    for N in [1, 2, 3, 5]:
        print(f"\n--- Testing buffer_reserve={N} ---")
        yard2 = YardState(yard_layout)
        yard2.load_initial_state(initial_state)
        strategy2 = SmartStackStrategy()
        strategy2.initialize(yard_layout, initial_state)
        
        total_reshuffles = 0
        overflow_placements = 0  # times we couldn't respect the buffer
        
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
                # Get the presim position
                pos = strategy2.place_container(yard2, event)
                
                # Check: would placing here leave < N empty stacks?
                block = pos.block
                empty_after = count_empty_stacks(yard2, block)
                # If we're placing on an empty stack, it reduces empty count by 1
                if yard2.get_stack_height(block, pos.bay, pos.row) == 0:
                    empty_after -= 1
                
                if empty_after < N:
                    # Try to find a better position in another block
                    # that has more empty stacks
                    alt_pos = _find_buffer_respecting_pos(
                        yard2, strategy2, event, N)
                    if alt_pos:
                        pos = alt_pos
                    else:
                        overflow_placements += 1
                
                yard2.place_container(container, pos)
                
            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard2.get_container_position(event.container_id)
                if pos is None:
                    continue
                
                above = yard2.get_containers_above(event.container_id)
                total_reshuffles += len(above)
                
                if above:
                    temp_containers = []
                    for cid in reversed(above):
                        info = yard2.get_container_info(cid)
                        removed_pos = yard2.remove_container(cid)
                        if removed_pos and info:
                            temp_containers.append((cid, info))
                    yard2.remove_container(event.container_id)
                    for cid, cont in reversed(temp_containers):
                        reposition = _find_reshuffle_pos(yard2, pos.block)
                        if reposition:
                            yard2.place_container(cont, reposition)
                else:
                    yard2.remove_container(event.container_id)
        
        print(f"  Reshuffles: {total_reshuffles} (baseline: 1757)")
        print(f"  Overflow placements: {overflow_placements}")


def _find_buffer_respecting_pos(yard, strategy, event, N):
    """Find an RI=0 position that respects buffer constraints."""
    cid = event.container_id
    my_seq = strategy._seq.get(cid, NEVER_RETRIEVED)
    
    best_pos = None
    best_key = (999, 999, float("inf"), 999)
    
    for block_name, bi in yard.blocks.items():
        empty = count_empty_stacks(yard, block_name)
        
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard.get_stack_height(block_name, bay, row)
                if h >= bi.tiers:
                    continue
                
                # Check buffer constraint
                if h == 0:
                    # Placing here uses an empty stack
                    if empty - 1 < N:
                        continue  # Skip: would violate buffer
                
                ri = 0
                top_seq = NEVER_RETRIEVED
                for tier in range(1, h + 1):
                    below_cid = yard.get_container_at(block_name, bay, row, tier)
                    if below_cid:
                        below_seq = strategy._seq.get(below_cid, NEVER_RETRIEVED)
                        if below_seq < my_seq:
                            ri += 1
                        if tier == h:
                            top_seq = below_seq
                
                hot = strategy._hot_stacks.get((block_name, bay, row), 0)
                
                if h == 0:
                    seq_gap = 0.0
                elif top_seq >= my_seq:
                    seq_gap = top_seq - my_seq
                else:
                    seq_gap = float("inf")
                
                key = (ri, hot, seq_gap, h)
                if key < best_key:
                    best_key = key
                    best_pos = Position(block_name, bay, row, h + 1)
    
    return best_pos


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
    analyze_buffer_needs(split)
