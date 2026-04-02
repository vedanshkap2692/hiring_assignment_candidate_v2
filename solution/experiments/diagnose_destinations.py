"""
Analyze: When initial containers are reshuffled, do they end up in positions
that cause MORE cascading reshuffles later? Can we influence this?

Key question: The simulator puts reshuffled containers on the SHORTEST stack
in the same block. If we intentionally keep certain stacks short (by not
placing containers there), can we create "landing zones" that guide
reshuffled containers to good positions?
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Event, Position, Container
from src.yard_state import YardState
from src.event_reader import read_events
from solution.strategy import SmartStackStrategy

NEVER_RETRIEVED = float("inf")


def analyze_reshuffle_destinations(data_dir):
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")
    events_path = os.path.join(data_dir, "events.jsonl")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    events = read_events(events_path)

    os.environ["DATA_DIR"] = data_dir
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    # Track containers that get reshuffled and where they end up
    reshuffle_destinations = []  # (cid, original_block, orig_bay, orig_row, dest_block, dest_bay, dest_row, dest_height)
    
    # Track if reshuffled containers later cause more reshuffles
    reshuffled_containers = set()
    reshuffled_causing_reshuffles = 0
    
    # Track: when a container is reshuffled, what's its seq?
    # If it has a late seq and lands on top of an early-seq container, that's bad.
    bad_reshuffle_landings = 0
    total_reshuffle_landings = 0

    total_reshuffles = 0
    total_retrievals = 0
    
    # Count how many of the 196 reshuffled-blockers come from which retrievals
    reshuffle_chain_depth = defaultdict(int)  # depth -> count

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
            reshuffles = len(above)
            total_reshuffles += reshuffles

            if reshuffles > 0:
                # Check if any blockers were previously reshuffled
                for cid in above:
                    if cid in reshuffled_containers:
                        reshuffled_causing_reshuffles += 1

                # Do the retrieval with tracking
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info, removed_pos))
                yard.remove_container(event.container_id)

                for cid, cont, orig_pos in reversed(temp_containers):
                    reposition = _find_reshuffle_position(yard, pos.block, cont)
                    if reposition:
                        yard.place_container(cont, reposition)
                        reshuffled_containers.add(cid)
                        total_reshuffle_landings += 1
                        
                        # Check: is this a bad landing?
                        # Look at what's below in the destination stack
                        cid_seq = strategy._seq.get(cid, NEVER_RETRIEVED)
                        dest_h = reposition.tier - 1  # containers below
                        is_bad = False
                        for t in range(1, dest_h + 1):
                            below_cid = yard.get_container_at(
                                reposition.block, reposition.bay, reposition.row, t)
                            if below_cid and below_cid != cid:
                                below_seq = strategy._seq.get(below_cid, NEVER_RETRIEVED)
                                if below_seq < cid_seq:
                                    is_bad = True
                                    break
                        if is_bad:
                            bad_reshuffle_landings += 1

                        reshuffle_destinations.append({
                            "cid": cid,
                            "seq": cid_seq,
                            "from_block": orig_pos.block,
                            "to_block": reposition.block,
                            "to_tier": reposition.tier,
                            "same_bay_row": (orig_pos.bay == reposition.bay and orig_pos.row == reposition.row),
                            "is_bad_landing": is_bad,
                        })
            else:
                yard.remove_container(event.container_id)

            strategy.on_container_retrieved(event.container_id, pos, reshuffles)

    print(f"\n=== RESHUFFLE DESTINATION ANALYSIS: {data_dir} ===")
    print(f"Total reshuffles: {total_reshuffles}")
    print(f"Total reshuffle landings tracked: {total_reshuffle_landings}")
    print(f"Bad landings (reshuffled container blocks earlier-seq below): {bad_reshuffle_landings} ({100*bad_reshuffle_landings/max(total_reshuffle_landings,1):.1f}%)")
    print(f"Reshuffled containers that later caused more reshuffles: {reshuffled_causing_reshuffles}")
    
    # How many reshuffled containers ended up in same bay/row?
    same_stack = sum(1 for d in reshuffle_destinations if d["same_bay_row"])
    diff_stack = sum(1 for d in reshuffle_destinations if not d["same_bay_row"])
    print(f"Reshuffled to same stack: {same_stack}")
    print(f"Reshuffled to different stack: {diff_stack}")
    
    # Landing tier distribution
    from collections import Counter
    tier_dist = Counter(d["to_tier"] for d in reshuffle_destinations)
    print(f"\nLanding tier distribution:")
    for t in sorted(tier_dist.keys()):
        print(f"  tier {t}: {tier_dist[t]}")
    
    # Cross-block reshuffles
    cross_block = sum(1 for d in reshuffle_destinations if d["from_block"] != d["to_block"])
    print(f"\nCross-block reshuffles: {cross_block}")
    
    # The critical question: how many of the bad landings eventually cause future reshuffles?
    bad_landing_cids = {d["cid"] for d in reshuffle_destinations if d["is_bad_landing"]}
    print(f"\nContainers with bad landings: {len(bad_landing_cids)}")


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
    analyze_reshuffle_destinations(data_dir)
