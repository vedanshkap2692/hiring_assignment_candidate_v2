#!/usr/bin/env python3
"""Analyze reshuffle patterns per block to find optimization opportunities."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Position
from src.yard_state import YardState
from src.event_reader import read_events
from src.simulator import Simulator
from solution.strategy import SmartStackStrategy

data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"

with open(os.path.join(data_dir, "initial_state.json")) as f:
    initial_state = json.load(f)
with open("data/yard_layout.json") as f:
    yard_layout = json.load(f)

events_parsed = read_events(os.path.join(data_dir, "events.jsonl"))

os.environ["DATA_DIR"] = data_dir
strategy = SmartStackStrategy()
strategy.initialize(yard_layout, initial_state)

yard = YardState(yard_layout)
yard.load_initial_state(initial_state)

# Track reshuffles per block
reshuffles_per_block = {}
retrievals_per_block = {}

for event in events_parsed:
    strategy.on_event(event)
    if event.type in ("DISCHARGE", "TRUCK_RECV"):
        container = event.to_container()
        position = strategy.place_container(yard, event)
        yard.place_container(container, position)
        strategy.on_container_retrieved(event.container_id, position, 0)
    elif event.type in ("LOAD", "TRUCK_DLVR"):
        pos = yard.get_container_position(event.container_id)
        if pos is None:
            continue
        above = yard.get_containers_above(event.container_id)
        block = pos.block
        retrievals_per_block[block] = retrievals_per_block.get(block, 0) + 1
        
        if above:
            reshuffles_per_block[block] = reshuffles_per_block.get(block, 0) + len(above)
            # Simulate reshuffles
            temp = []
            for cid in reversed(above):
                info = yard.get_container_info(cid)
                rp = yard.remove_container(cid)
                if rp and info:
                    temp.append((cid, info))
            yard.remove_container(event.container_id)
            for cid, cont in reversed(temp):
                bi = yard.blocks.get(block)
                best_pos = None
                best_h = bi.tiers + 1
                for bay in range(1, bi.bays + 1):
                    for row in range(1, bi.rows + 1):
                        h = yard.get_stack_height(block, bay, row)
                        if h < bi.tiers and h < best_h:
                            best_h = h
                            best_pos = Position(block, bay, row, h + 1)
                if best_pos:
                    yard.place_container(cont, best_pos)
            strategy.on_container_retrieved(event.container_id, pos, len(above))
        else:
            yard.remove_container(event.container_id)
            strategy.on_container_retrieved(event.container_id, pos, 0)

print(f"Dataset: {data_dir}\n")
print(f"{'Block':<8} {'Stacks':>8} {'Retrievals':>12} {'Reshuffles':>12} {'R/R':>8}")
print("-" * 52)

total_r = 0
total_rs = 0
for block in sorted(yard_layout["blocks"].keys()):
    bi = yard_layout["blocks"][block]
    stacks = bi["bays"] * bi["rows"]
    ret = retrievals_per_block.get(block, 0)
    rs = reshuffles_per_block.get(block, 0)
    rr = rs / ret if ret > 0 else 0
    total_r += ret
    total_rs += rs
    print(f"{block:<8} {stacks:>8} {ret:>12} {rs:>12} {rr:>8.4f}")

print("-" * 52)
print(f"{'Total':<8} {'':>8} {total_r:>12} {total_rs:>12} {total_rs/total_r:>8.4f}")

# Also show initial state container counts per block
print(f"\nInitial state containers per block:")
init_per_block = {}
for entry in initial_state.get("containers", []):
    b = entry["position"]["block"]
    init_per_block[b] = init_per_block.get(b, 0) + 1
for block in sorted(init_per_block.keys()):
    bi = yard_layout["blocks"][block]
    cap = bi["bays"] * bi["rows"] * bi["tiers"]
    print(f"  {block}: {init_per_block[block]} / {cap} ({100*init_per_block[block]/cap:.1f}%)")

# Hot stacks per block
print(f"\nHot stacks per block:")
for block in sorted(yard_layout["blocks"].keys()):
    count = sum(1 for (b, _, _) in strategy._hot_stacks if b == block)
    total_inv = sum(v for (b, _, _), v in strategy._hot_stacks.items() if b == block)
    print(f"  {block}: {count} hot stacks, total inv/hot score: {total_inv}")
