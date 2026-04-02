"""
Deep cascade chain analysis: trace every reshuffle and identify
which reshuffled containers later cause additional reshuffles.
Focus on understanding the causal chains and whether placement
changes could break them.
"""
import json
import os
import sys
import copy
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Container, Event, Position
from src.yard_state import YardState
from solution.strategy import SmartStackStrategy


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

    # Initialize strategy
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)

    # Run simulation tracking cascade chains
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    # Track: which containers were reshuffled and where they landed
    # reshuffled_containers[cid] = [(from_pos, to_pos, caused_by_retrieval_cid)]
    reshuffled_history = defaultdict(list)
    # For each retrieval: how many reshuffles, and were any of those containers
    # themselves previously reshuffled?
    retrieval_info = []
    # Track containers that were placed by our strategy vs initial state
    placed_by_strategy = set()
    # Track where each container currently is (for analysis)
    initial_containers = set(e["container_id"] for e in initial_state.get("containers", []))
    
    total_reshuffles = 0
    reshuffles_of_initial = 0
    reshuffles_of_placed = 0
    reshuffles_of_previously_reshuffled = 0
    cascade_chains = []  # chains of reshuffles causing more reshuffles
    
    # Block-level analysis
    block_reshuffles = defaultdict(int)
    block_placements = defaultdict(int)
    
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
            block_placements[position.block] += 1
            
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            
            above = yard.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles += reshuffles
            
            if reshuffles > 0:
                block = pos.block
                block_reshuffles[block] += reshuffles
                
                # Analyze what's being reshuffled
                reshuffle_details = []
                for cid in above:
                    origin = "initial" if cid in initial_containers and cid not in placed_by_strategy else "placed"
                    was_reshuffled = len(reshuffled_history[cid]) > 0
                    if origin == "initial":
                        reshuffles_of_initial += 1
                    else:
                        reshuffles_of_placed += 1
                    if was_reshuffled:
                        reshuffles_of_previously_reshuffled += 1
                    reshuffle_details.append({
                        "cid": cid,
                        "origin": origin,
                        "was_reshuffled_before": was_reshuffled,
                        "reshuffle_count": len(reshuffled_history[cid]),
                    })
                
                retrieval_info.append({
                    "target": event.container_id,
                    "block": block,
                    "reshuffles": reshuffles,
                    "details": reshuffle_details,
                })
                
                # Do the actual reshuffle (mirrors simulator logic)
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info, removed_pos))
                yard.remove_container(event.container_id)
                for cid, cont, from_pos in reversed(temp_containers):
                    reposition = _find_reshuffle_pos(yard, block)
                    if reposition:
                        yard.place_container(cont, reposition)
                        reshuffled_history[cid].append({
                            "from": (from_pos.block, from_pos.bay, from_pos.row),
                            "to": (reposition.block, reposition.bay, reposition.row),
                            "caused_by": event.container_id,
                        })
            else:
                yard.remove_container(event.container_id)
    
    # Analysis output
    print(f"=== CASCADE ANALYSIS ({split}) ===")
    print(f"Total reshuffles: {total_reshuffles}")
    print(f"  Of initial-state containers: {reshuffles_of_initial}")
    print(f"  Of strategy-placed containers: {reshuffles_of_placed}")
    print(f"  Of previously-reshuffled containers: {reshuffles_of_previously_reshuffled}")
    print()
    
    # How many containers were reshuffled multiple times?
    multi_reshuffled = {cid: hist for cid, hist in reshuffled_history.items() if len(hist) > 1}
    print(f"Containers reshuffled multiple times: {len(multi_reshuffled)}")
    total_extra = sum(len(h) - 1 for h in multi_reshuffled.values())
    print(f"  Extra reshuffles from repeat reshuffling: {total_extra}")
    
    for cid, hist in sorted(multi_reshuffled.items(), key=lambda x: -len(x[1]))[:10]:
        print(f"  {cid}: reshuffled {len(hist)} times")
        for h in hist:
            print(f"    {h['from']} -> {h['to']} (caused by retrieval of {h['caused_by']})")
    
    print()
    print("Block-level analysis:")
    for block in sorted(block_reshuffles.keys()):
        r = block_reshuffles[block]
        p = block_placements.get(block, 0)
        print(f"  {block}: {r} reshuffles, {p} placements")
    
    # Reshuffle depth distribution
    print()
    depth_counts = defaultdict(int)
    for info in retrieval_info:
        depth_counts[info["reshuffles"]] += 1
    print("Reshuffle depth distribution:")
    for depth in sorted(depth_counts.keys()):
        print(f"  depth={depth}: {depth_counts[depth]} retrievals")
    
    # Analyze: for reshuffled containers, how many end up in a position
    # where they LATER get reshuffled again? This is the cascade chain.
    print()
    print("Cascade chain analysis:")
    chain_lengths = []
    for cid, hist in reshuffled_history.items():
        if len(hist) > 1:
            chain_lengths.append(len(hist))
    if chain_lengths:
        print(f"  Max chain length: {max(chain_lengths)}")
        print(f"  Avg chain length: {sum(chain_lengths)/len(chain_lengths):.2f}")
        print(f"  Total chains: {len(chain_lengths)}")
    
    # Can we identify patterns in WHERE reshuffled containers land
    # that cause problems?
    print()
    print("Reshuffle destination analysis:")
    dest_causes_more = 0
    dest_no_more = 0
    for cid, hist in reshuffled_history.items():
        for i, h in enumerate(hist):
            if i < len(hist) - 1:
                dest_causes_more += 1
            else:
                dest_no_more += 1
    print(f"  Reshuffle landings that led to another reshuffle: {dest_causes_more}")
    print(f"  Reshuffle landings that did NOT lead to another reshuffle: {dest_no_more}")
    
    # Analyze: initial state containers that are NEVER retrieved but get reshuffled
    print()
    never_retrieved_reshuffled = 0
    for cid, hist in reshuffled_history.items():
        seq = strategy._seq.get(cid, float("inf"))
        if seq == float("inf") and len(hist) > 0:
            never_retrieved_reshuffled += 1
    print(f"Never-retrieved containers that got reshuffled: {never_retrieved_reshuffled}")
    
    # Key question: For each retrieval with reshuffles, are the blocking
    # containers ones WE placed or initial-state ones?
    print()
    retrievals_blocked_by_initial_only = 0
    retrievals_blocked_by_placed_only = 0
    retrievals_blocked_by_mixed = 0
    for info in retrieval_info:
        origins = set(d["origin"] for d in info["details"])
        if origins == {"initial"}:
            retrievals_blocked_by_initial_only += 1
        elif origins == {"placed"}:
            retrievals_blocked_by_placed_only += 1
        else:
            retrievals_blocked_by_mixed += 1
    print(f"Retrievals blocked by initial-only containers: {retrievals_blocked_by_initial_only}")
    print(f"Retrievals blocked by placed-only containers: {retrievals_blocked_by_placed_only}")
    print(f"Retrievals blocked by mixed containers: {retrievals_blocked_by_mixed}")
    
    # Look at placed containers that block: were they placed with RI=0?
    # If so, it means a reshuffled container was placed on top of them,
    # creating the blocking situation.
    print()
    print("--- Placed containers causing blocks ---")
    placed_blocking = defaultdict(int)
    for info in retrieval_info:
        for d in info["details"]:
            if d["origin"] == "placed":
                placed_blocking[d["cid"]] += 1
    print(f"Total placed containers involved in reshuffles: {len(placed_blocking)}")
    print(f"Total reshuffles involving placed containers: {sum(placed_blocking.values())}")


def _find_reshuffle_pos(yard, block):
    """Mirror simulator's reshuffle logic."""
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
