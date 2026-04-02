#!/usr/bin/env python3
"""
Deep cascade analysis: understand the mechanics of remaining reshuffles.

For each reshuffle event, understand:
1. Was the blocking container from initial state, our placement, or a previous reshuffle?
2. Where does the reshuffled container land?  
3. Does it cause further cascades later?
4. How many "levels" of cascade do we see?
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Event, Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState
from src.simulator import Simulator
from src.event_reader import read_events

NEVER_RETRIEVED = float("inf")

data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"

with open(os.path.join(data_dir, "events.jsonl")) as f:
    events_raw = [json.loads(line) for line in f]
with open(os.path.join(data_dir, "initial_state.json")) as f:
    initial_state = json.load(f)
with open("data/yard_layout.json") as f:
    yard_layout = json.load(f)


# Build oracle
retrieval_queues = {}
rseq = 0
for ev in events_raw:
    if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
        cid = ev["container_id"]
        if cid not in retrieval_queues:
            retrieval_queues[cid] = []
        retrieval_queues[cid].append(rseq)
        rseq += 1

seq_map = {}
placement_seq = {}
consumed = {}
for ev in events_raw:
    cid = ev["container_id"]
    etype = ev.get("type", "")
    if etype in ("LOAD", "TRUCK_DLVR"):
        consumed[cid] = consumed.get(cid, 0) + 1
    elif etype in ("DISCHARGE", "TRUCK_RECV"):
        nc = consumed.get(cid, 0)
        seqs = retrieval_queues.get(cid, [])
        placement_seq[ev["event_id"]] = seqs[nc] if nc < len(seqs) else NEVER_RETRIEVED

for entry in initial_state.get("containers", []):
    cid = entry["container_id"]
    seqs = retrieval_queues.get(cid, [])
    seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED


# Track container origins
ORIGIN_INITIAL = "initial"
ORIGIN_PLACED = "placed"      # our placement
ORIGIN_RESHUFFLE = "reshuffle"  # reshuffled by simulator

container_origin = {}  # cid -> origin type
reshuffle_generation = {}  # cid -> how many times it was reshuffled

for entry in initial_state.get("containers", []):
    container_origin[entry["container_id"]] = ORIGIN_INITIAL
    reshuffle_generation[entry["container_id"]] = 0


# Now simulate manually with our strategy loaded
from solution.strategy import SmartStackStrategy

os.environ["DATA_DIR"] = data_dir
strategy = SmartStackStrategy()
strategy.initialize(yard_layout, initial_state)

yard = YardState(yard_layout)
yard.load_initial_state(initial_state)

events_parsed = read_events(os.path.join(data_dir, "events.jsonl"))

total_reshuffles = 0
reshuffle_by_origin = {ORIGIN_INITIAL: 0, ORIGIN_PLACED: 0, ORIGIN_RESHUFFLE: 0}
cascade_depths = []  # number of containers above per retrieval
reshuffle_landing_creates_blocking = 0
total_reshuffles_that_later_cause_reshuffles = 0
reshuffled_containers = set()

# Track which containers were reshuffled and later caused reshuffles
containers_reshuffled_into = {}  # cid -> (block, bay, row) where they landed

for event in events_parsed:
    strategy.on_event(event)
    
    if event.type in ("DISCHARGE", "TRUCK_RECV"):
        container = event.to_container()
        position = strategy.place_container(yard, event)
        yard.place_container(container, position)
        container_origin[event.container_id] = ORIGIN_PLACED
        reshuffle_generation[event.container_id] = 0
        strategy.on_container_retrieved(event.container_id, position, 0)
        
    elif event.type in ("LOAD", "TRUCK_DLVR"):
        pos = yard.get_container_position(event.container_id)
        if pos is None:
            continue
        above = yard.get_containers_above(event.container_id)
        if above:
            cascade_depths.append(len(above))
            total_reshuffles += len(above)
            
            for blocker_cid in above:
                origin = container_origin.get(blocker_cid, "unknown")
                reshuffle_by_origin[origin] = reshuffle_by_origin.get(origin, 0) + 1
                
                # Check if this container was itself reshuffled before
                if blocker_cid in reshuffled_containers:
                    total_reshuffles_that_later_cause_reshuffles += 1
            
            # Simulate reshuffles
            temp = []
            for cid in reversed(above):
                info = yard.get_container_info(cid)
                rp = yard.remove_container(cid)
                if rp and info:
                    temp.append((cid, info))
            yard.remove_container(event.container_id)
            
            for cid, cont in reversed(temp):
                # Find shortest stack in same block (mirrors simulator)
                bi = yard.blocks.get(pos.block)
                best_pos = None
                best_h = bi.tiers + 1 if bi else 6
                for bay in range(1, bi.bays + 1):
                    for row in range(1, bi.rows + 1):
                        h = yard.get_stack_height(pos.block, bay, row)
                        if h < bi.tiers and h < best_h:
                            best_h = h
                            best_pos = Position(pos.block, bay, row, h + 1)
                if best_pos:
                    yard.place_container(cont, best_pos)
                    container_origin[cid] = ORIGIN_RESHUFFLE
                    reshuffle_generation[cid] = reshuffle_generation.get(cid, 0) + 1
                    reshuffled_containers.add(cid)
                    containers_reshuffled_into[cid] = (best_pos.block, best_pos.bay, best_pos.row)
            
            strategy.on_container_retrieved(event.container_id, pos, len(above))
        else:
            yard.remove_container(event.container_id)
            strategy.on_container_retrieved(event.container_id, pos, 0)


print(f"Dataset: {data_dir}")
print(f"Total reshuffles: {total_reshuffles}")
print()
print("Reshuffles by blocking container origin:")
for origin, count in sorted(reshuffle_by_origin.items()):
    pct = 100.0 * count / total_reshuffles if total_reshuffles else 0
    print(f"  {origin}: {count} ({pct:.1f}%)")
print()

print(f"Cascade depths (containers above target):")
from collections import Counter
depth_counts = Counter(cascade_depths)
for depth in sorted(depth_counts.keys()):
    print(f"  depth {depth}: {depth_counts[depth]} retrievals")
print()

print(f"Reshuffled containers that later caused more reshuffles: {total_reshuffles_that_later_cause_reshuffles}")
print(f"  ({100.0*total_reshuffles_that_later_cause_reshuffles/total_reshuffles:.1f}% of all reshuffles)")
print()

# Generation distribution
gen_counts = Counter(reshuffle_generation[cid] for cid in reshuffled_containers)
print("Reshuffle generations (how many times a container was reshuffled):")
for gen in sorted(gen_counts.keys()):
    print(f"  gen {gen}: {gen_counts[gen]} containers")
