"""
Diagnostic script: Understand where reshuffles come from and identify optimization opportunities.
Runs the simulation with detailed tracking of every reshuffle.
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


def analyze(data_dir):
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")
    events_path = os.path.join(data_dir, "events.jsonl")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    events = read_events(events_path)

    # Track which containers were in initial state
    initial_cids = {e["container_id"] for e in initial_state.get("containers", [])}

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    os.environ["DATA_DIR"] = data_dir
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)

    # Tracking
    total_reshuffles = 0
    total_retrievals = 0
    reshuffles_from_initial = 0  # Target was initial state container
    reshuffles_from_placed = 0   # Target was placed by us
    blocking_initial_count = 0   # Blocker was initial state container
    blocking_placed_count = 0    # Blocker was placed by us
    blocking_reshuffled_count = 0  # Blocker was a reshuffled container

    # Track which containers we placed vs were reshuffled
    placed_by_us = set()
    was_reshuffled = set()

    # Per-block reshuffle stats
    block_reshuffles = defaultdict(int)

    # Track reshuffle cascades
    cascade_sizes = []

    # Track height at retrieval
    height_at_retrieval = []

    # Events by type
    retrieval_details = []

    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            position = strategy.place_container(yard, event)
            success = yard.place_container(container, position)
            if success:
                placed_by_us.add(event.container_id)

        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue

            above = yard.get_containers_above(event.container_id)
            reshuffles = len(above)
            total_reshuffles += reshuffles

            if reshuffles > 0:
                h = yard.get_stack_height(pos.block, pos.bay, pos.row)
                height_at_retrieval.append(h)
                cascade_sizes.append(reshuffles)

                # Who is the target?
                target_initial = event.container_id in initial_cids
                if target_initial:
                    reshuffles_from_initial += reshuffles
                else:
                    reshuffles_from_placed += reshuffles

                # Who are the blockers?
                for blocker_cid in above:
                    if blocker_cid in initial_cids and blocker_cid not in placed_by_us:
                        blocking_initial_count += 1
                    elif blocker_cid in placed_by_us:
                        blocking_placed_count += 1
                    else:
                        blocking_reshuffled_count += 1

                block_reshuffles[pos.block] += reshuffles

                # Detailed logging for placed containers causing reshuffles
                if reshuffles > 0:
                    retrieval_details.append({
                        "target": event.container_id,
                        "target_initial": target_initial,
                        "block": pos.block,
                        "bay": pos.bay,
                        "row": pos.row,
                        "height": h,
                        "reshuffles": reshuffles,
                        "blockers_initial": sum(1 for c in above if c in initial_cids and c not in placed_by_us),
                        "blockers_placed": sum(1 for c in above if c in placed_by_us),
                        "blockers_reshuffled": sum(1 for c in above if c not in initial_cids and c not in placed_by_us),
                        "target_seq": strategy._seq.get(event.container_id, float("inf")),
                    })

            # Do the retrieval
            if above:
                temp_containers = []
                for cid in reversed(above):
                    info = yard.get_container_info(cid)
                    removed_pos = yard.remove_container(cid)
                    if removed_pos and info:
                        temp_containers.append((cid, info))
                yard.remove_container(event.container_id)
                for cid, cont in reversed(temp_containers):
                    reposition = _find_reshuffle_position(yard, pos.block, cont)
                    if reposition:
                        yard.place_container(cont, reposition)
                        was_reshuffled.add(cid)
            else:
                yard.remove_container(event.container_id)

            strategy.on_container_retrieved(event.container_id, pos, reshuffles)

    print(f"\n=== DIAGNOSTIC REPORT: {data_dir} ===")
    print(f"Total retrievals: {total_retrievals}")
    print(f"Total reshuffles: {total_reshuffles}")
    print(f"R/R ratio: {total_reshuffles/total_retrievals:.4f}")
    print()
    print("--- Source of reshuffles (by target) ---")
    print(f"  Initial-state targets: {reshuffles_from_initial} ({100*reshuffles_from_initial/max(total_reshuffles,1):.1f}%)")
    print(f"  Our-placed targets:    {reshuffles_from_placed} ({100*reshuffles_from_placed/max(total_reshuffles,1):.1f}%)")
    print()
    print("--- Blocking containers ---")
    print(f"  Initial-state blockers: {blocking_initial_count} ({100*blocking_initial_count/max(total_reshuffles,1):.1f}%)")
    print(f"  Our-placed blockers:    {blocking_placed_count} ({100*blocking_placed_count/max(total_reshuffles,1):.1f}%)")
    print(f"  Reshuffled blockers:    {blocking_reshuffled_count} ({100*blocking_reshuffled_count/max(total_reshuffles,1):.1f}%)")
    print()
    print("--- Per-block reshuffles ---")
    for block in sorted(block_reshuffles.keys()):
        print(f"  {block}: {block_reshuffles[block]}")
    print()
    print("--- Cascade size distribution ---")
    if cascade_sizes:
        from collections import Counter
        cc = Counter(cascade_sizes)
        for size in sorted(cc.keys()):
            print(f"  {size} reshuffles: {cc[size]} times")
    print()
    print("--- Stack height at retrieval (when reshuffles > 0) ---")
    if height_at_retrieval:
        from collections import Counter
        hc = Counter(height_at_retrieval)
        for h in sorted(hc.keys()):
            print(f"  height {h}: {hc[h]} times")
    print()

    # Top 20 worst retrieval events
    retrieval_details.sort(key=lambda x: -x["reshuffles"])
    print("--- Top 20 worst retrievals ---")
    for d in retrieval_details[:20]:
        print(f"  {d['target']} block={d['block']} bay={d['bay']} row={d['row']} "
              f"h={d['height']} reshuffles={d['reshuffles']} "
              f"blockers(init={d['blockers_initial']} placed={d['blockers_placed']} reshuf={d['blockers_reshuffled']}) "
              f"seq={d['target_seq']}")

    # Count how many of OUR placements caused reshuffles when they were later retrieved  
    our_placed_target_details = [d for d in retrieval_details if not d['target_initial']]
    our_placed_target_reshuffles = sum(d['reshuffles'] for d in our_placed_target_details)
    print(f"\n--- Our placed containers that got reshuffled on retrieval ---")
    print(f"  Count: {len(our_placed_target_details)}")
    print(f"  Total reshuffles: {our_placed_target_reshuffles}")
    
    # Count how many reshuffles come from our containers BLOCKING others
    print(f"\n--- Our containers blocking others ---")
    print(f"  Our placed containers causing blocks: {blocking_placed_count}")

    # Analyze: could we have placed in different blocks to avoid initial-state inversions?
    print(f"\n--- Key insight ---")
    print(f"  Reshuffles caused by initial-state disorder: {blocking_initial_count} blockers from initial")
    print(f"  Reshuffles caused by our placements blocking: {blocking_placed_count}")
    print(f"  If we eliminated ALL our-placement blocking: R/R would be {(total_reshuffles - blocking_placed_count)/total_retrievals:.4f}")


def _find_reshuffle_position(yard, block, container):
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
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"
    analyze(data_dir)
