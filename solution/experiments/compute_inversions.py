"""
Compute initial-state inversions directly: identify which stacks will have
reshuffles based purely on the initial state and known retrieval order.
No simulation needed - this can be done in initialize().
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Position
from src.yard_state import YardState
from src.event_reader import read_events

NEVER_RETRIEVED = float("inf")


def compute_initial_inversions(data_dir):
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    events_data = read_events(os.path.join(data_dir, "events.jsonl"))

    # Build seq for initial state containers (same logic as strategy)
    retrieval_queues = {}
    retrieval_seq = 0
    for ev_obj in events_data:
        ev = {"type": ev_obj.type, "container_id": ev_obj.container_id, "event_id": ev_obj.event_id}
        if ev["type"] in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    initial_seq = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        if seqs:
            initial_seq[cid] = seqs[0]
        else:
            initial_seq[cid] = NEVER_RETRIEVED

    # Build the yard
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    # Count inversions per stack
    # An inversion: container at tier t has seq < container at tier t+k (k>0)
    # i.e., a container below is retrieved BEFORE a container above it
    stack_inversions = {}  # (block, bay, row) -> number of inversions
    stack_early_below = {}  # (block, bay, row) -> how early the earliest-retrieved container is
    
    total_inversions = 0
    hot_stacks = set()
    
    for block_name, bi in yard.blocks.items():
        for bay in range(1, bi.bays + 1):
            for row in range(1, bi.rows + 1):
                h = yard.get_stack_height(block_name, bay, row)
                if h <= 1:
                    continue
                
                inversions = 0
                earliest_seq = NEVER_RETRIEVED
                # Check each pair: is there a container below that's retrieved before one above?
                seqs_in_stack = []
                for tier in range(1, h + 1):
                    cid = yard.get_container_at(block_name, bay, row, tier)
                    if cid:
                        s = initial_seq.get(cid, NEVER_RETRIEVED)
                        seqs_in_stack.append(s)
                        if s < earliest_seq:
                            earliest_seq = s
                    else:
                        seqs_in_stack.append(NEVER_RETRIEVED)
                
                # Count inversions: for each container, count how many containers ABOVE have lower seq
                for i in range(len(seqs_in_stack)):
                    for j in range(i + 1, len(seqs_in_stack)):
                        if seqs_in_stack[i] > seqs_in_stack[j] and seqs_in_stack[j] != NEVER_RETRIEVED:
                            # Container at tier j+1 (higher) is retrieved before container at tier i+1 (lower)
                            # Wait, actually the inversion that MATTERS is:
                            # container at lower tier (i) is retrieved BEFORE container at higher tier (j)
                            # Because the higher container BLOCKS the lower one
                            pass
                    # Actually: inversions = count of containers ABOVE tier i with seq > seq[i]
                    # No wait — a reshuffle happens when we want to retrieve container at tier i
                    # but containers at tiers i+1, i+2, ..., h are above it.
                    # The reshuffle count = containers above the target.
                    pass
                
                # Simpler: for each container in the stack, how many containers are above it
                # that would need to be reshuffled when it's retrieved?
                # The earliest-retrieved container in the stack will cause reshuffles
                # equal to the number of containers above it.
                for i in range(len(seqs_in_stack)):
                    if seqs_in_stack[i] == NEVER_RETRIEVED:
                        continue
                    # This container will be retrieved. How many above it?
                    above_count = 0
                    for j in range(i + 1, len(seqs_in_stack)):
                        # Containers above it that are still there when it's retrieved
                        # (they must have seq > seqs_in_stack[i])
                        if seqs_in_stack[j] > seqs_in_stack[i]:
                            above_count += 1
                    inversions += above_count
                
                stack_inversions[(block_name, bay, row)] = inversions
                stack_early_below[(block_name, bay, row)] = earliest_seq
                total_inversions += inversions
                if inversions > 0:
                    hot_stacks.add((block_name, bay, row))
    
    print(f"=== Initial State Inversion Analysis: {data_dir} ===")
    print(f"Total stacks: {sum(1 for b, bi in yard.blocks.items() for _ in range(bi.bays * bi.rows))}")
    print(f"Stacks with inversions: {len(hot_stacks)}")
    print(f"Total inversions (predicted reshuffles): {total_inversions}")
    
    # Distribution of inversions per stack
    from collections import Counter
    inv_dist = Counter(v for v in stack_inversions.values() if v > 0)
    print(f"\nInversion distribution per stack:")
    for inv_count in sorted(inv_dist.keys()):
        print(f"  {inv_count} inversions: {inv_dist[inv_count]} stacks")
    
    # This inversion count is an UPPER BOUND on reshuffles from initial state
    # because some containers may be retrieved before we place anything on them,
    # and reshuffled containers may land in good positions.
    
    # But it's a great proxy for "hot stacks" — stacks we should AVOID placing on
    
    # Show top 20 hottest stacks
    sorted_stacks = sorted(stack_inversions.items(), key=lambda x: -x[1])
    print(f"\nTop 20 stacks by inversion count:")
    for (block, bay, row), inv in sorted_stacks[:20]:
        h = yard.get_stack_height(block, bay, row)
        earliest = stack_early_below.get((block, bay, row), NEVER_RETRIEVED)
        print(f"  {block} bay={bay} row={row}: {inv} inversions, height={h}, earliest_seq={earliest}")

    return hot_stacks, stack_inversions


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"
    hot_stacks, inversions = compute_initial_inversions(data_dir)
