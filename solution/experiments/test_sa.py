"""
Simulated annealing on placement decisions.

Start with the baseline presim decisions. Then:
1. Randomly pick a placement decision
2. Randomly reassign it to a different RI=0 stack
3. Re-simulate to count reshuffles
4. Accept if better, or with probability exp(-delta/T)

This is computationally expensive but may find improvements
that greedy scoring cannot.

Optimization: Only re-simulate the BLOCK that changed, and only
from the point of the change onwards.

Actually, even smarter: since all reshuffles come from initial state,
and our placements don't directly cause reshuffles, we need to check
if the perturbation changes WHERE reshuffled containers land (by changing
stack heights at reshuffle time).
"""
import json
import os
import sys
import time
import random
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")


def simulate_reshuffles(yard_layout, initial_state, parsed_events, decisions, 
                        retrieval_queues, placement_seq):
    """Run full simulation and count reshuffles."""
    seq_map = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    total_reshuffles = 0
    for event in parsed_events:
        cid = event.container_id
        eid = event.event_id
        if eid in placement_seq:
            seq_map[cid] = placement_seq[eid]
        elif cid not in seq_map:
            seq_map[cid] = NEVER_RETRIEVED
            
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            pos = decisions.get(event.event_id)
            if pos and yard.is_position_valid(pos):
                yard.place_container(container, pos)
            else:
                # Fallback
                return float("inf")
                
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                block = pos.block
                temp_containers = []
                for cid2 in reversed(above):
                    info = yard.get_container_info(cid2)
                    removed_pos = yard.remove_container(cid2)
                    if removed_pos and info:
                        temp_containers.append((cid2, info))
                yard.remove_container(event.container_id)
                for cid2, cont in reversed(temp_containers):
                    bi = yard.blocks.get(block)
                    if not bi:
                        continue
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
            else:
                yard.remove_container(event.container_id)
    
    return total_reshuffles


def find_ri0_alternatives(yard_layout, initial_state, parsed_events, decisions,
                          retrieval_queues, placement_seq, target_eid):
    """Find all RI=0 alternative positions for a specific placement."""
    seq_map = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_map[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)
    
    for event in parsed_events:
        cid = event.container_id
        eid = event.event_id
        if eid in placement_seq:
            seq_map[cid] = placement_seq[eid]
        elif cid not in seq_map:
            seq_map[cid] = NEVER_RETRIEVED
            
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            if eid == target_eid:
                # This is the event we want alternatives for
                my_seq = seq_map.get(cid, NEVER_RETRIEVED)
                alternatives = []
                for block_name, bi in yard.blocks.items():
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard.get_stack_height(block_name, bay, row)
                            if h >= bi.tiers:
                                continue
                            ri = 0
                            for tier in range(1, h + 1):
                                below_cid = yard.get_container_at(block_name, bay, row, tier)
                                if below_cid:
                                    below_seq = seq_map.get(below_cid, NEVER_RETRIEVED)
                                    if below_seq < my_seq:
                                        ri += 1
                            if ri == 0:
                                alternatives.append(Position(block_name, bay, row, h + 1))
                return alternatives
            else:
                container = event.to_container()
                pos = decisions.get(eid)
                if pos and yard.is_position_valid(pos):
                    yard.place_container(container, pos)
                else:
                    return []
                    
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            if above:
                block = pos.block
                temp_containers = []
                for cid2 in reversed(above):
                    info = yard.get_container_info(cid2)
                    removed_pos = yard.remove_container(cid2)
                    if removed_pos and info:
                        temp_containers.append((cid2, info))
                yard.remove_container(event.container_id)
                for cid2, cont in reversed(temp_containers):
                    bi = yard.blocks.get(block)
                    if not bi:
                        continue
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
            else:
                yard.remove_container(event.container_id)
    
    return []


def run_sa(split="train", max_iters=100, initial_temp=10.0):
    """Run simulated annealing."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", split)
    os.environ["DATA_DIR"] = data_dir

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]

    retrieval_queues: Dict[str, List[int]] = {}
    retrieval_seq = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    placement_seq: Dict[str, float] = {}
    consumed: Dict[str, int] = {}
    for ev in events_data:
        cid = ev["container_id"]
        etype = ev.get("type", "")
        if etype in ("LOAD", "TRUCK_DLVR"):
            consumed[cid] = consumed.get(cid, 0) + 1
        elif etype in ("DISCHARGE", "TRUCK_RECV"):
            n_consumed = consumed.get(cid, 0)
            seqs = retrieval_queues.get(cid, [])
            if n_consumed < len(seqs):
                placement_seq[ev["event_id"]] = seqs[n_consumed]
            else:
                placement_seq[ev["event_id"]] = NEVER_RETRIEVED

    parsed_events = []
    placement_eids = []
    for ev in events_data:
        parsed_events.append(Event(
            event_id=ev["event_id"],
            timestamp=ev.get("timestamp", ""),
            type=ev["type"],
            container_id=ev["container_id"],
            size=ev.get("size", 20),
            weight_class=ev.get("weight_class", "MEDIUM"),
            vessel_id=ev.get("vessel_id", ""),
            port_of_discharge=ev.get("port_of_discharge", ""),
            departure_time=ev.get("departure_time", ""),
        ))
        if ev["type"] in ("DISCHARGE", "TRUCK_RECV"):
            placement_eids.append(ev["event_id"])

    # Get baseline decisions from strategy
    from solution.strategy import SmartStackStrategy
    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)
    
    yard_init = YardState(yard_layout)
    yard_init.load_initial_state(initial_state)
    
    decisions = {}
    for event in parsed_events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            pos = strategy.place_container(yard_init, event)
            yard_init.place_container(container, pos)
            decisions[event.event_id] = pos
        elif event.type in ("LOAD", "TRUCK_DLVR"):
            pos = yard_init.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard_init.get_containers_above(event.container_id)
            if above:
                temp = []
                for cid in reversed(above):
                    info = yard_init.get_container_info(cid)
                    rp = yard_init.remove_container(cid)
                    if rp and info:
                        temp.append((cid, info))
                yard_init.remove_container(event.container_id)
                for cid, cont in reversed(temp):
                    bi = yard_init.blocks.get(pos.block)
                    if not bi:
                        continue
                    bp, bh = None, bi.tiers + 1
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard_init.get_stack_height(pos.block, bay, row)
                            if h < bi.tiers and h < bh:
                                bh = h
                                bp = Position(pos.block, bay, row, h + 1)
                    if bp:
                        yard_init.place_container(cont, bp)
            else:
                yard_init.remove_container(event.container_id)

    baseline = simulate_reshuffles(yard_layout, initial_state, parsed_events, 
                                   decisions, retrieval_queues, placement_seq)
    print(f"Baseline: {baseline} reshuffles")
    
    # SA loop
    rng = random.Random(42)
    current_reshuffles = baseline
    best_reshuffles = baseline
    best_decisions = dict(decisions)
    
    improvements = 0
    start = time.time()
    
    for i in range(max_iters):
        # Pick a random placement to perturb
        eid = rng.choice(placement_eids)
        old_pos = decisions[eid]
        
        # Find RI=0 alternatives
        alts = find_ri0_alternatives(yard_layout, initial_state, parsed_events,
                                     decisions, retrieval_queues, placement_seq, eid)
        
        if not alts or len(alts) <= 1:
            continue
        
        # Pick a random alternative (different from current)
        alts = [a for a in alts if not (a.block == old_pos.block and 
                                         a.bay == old_pos.bay and 
                                         a.row == old_pos.row)]
        if not alts:
            continue
        
        new_pos = rng.choice(alts)
        decisions[eid] = new_pos
        
        # Evaluate
        new_reshuffles = simulate_reshuffles(yard_layout, initial_state, parsed_events,
                                             decisions, retrieval_queues, placement_seq)
        
        if new_reshuffles == float("inf"):
            # Invalid — revert
            decisions[eid] = old_pos
            continue
        
        delta = new_reshuffles - current_reshuffles
        temp = initial_temp * (1 - i / max_iters)
        
        if delta <= 0:
            # Accept improvement
            current_reshuffles = new_reshuffles
            if new_reshuffles < best_reshuffles:
                best_reshuffles = new_reshuffles
                best_decisions = dict(decisions)
                improvements += 1
                print(f"  Iter {i}: IMPROVED to {new_reshuffles} (Δ={delta})")
        elif temp > 0 and rng.random() < __import__('math').exp(-delta / max(temp, 0.01)):
            # Accept worse with probability
            current_reshuffles = new_reshuffles
        else:
            # Reject — revert
            decisions[eid] = old_pos
        
        if (i + 1) % 20 == 0:
            elapsed = time.time() - start
            print(f"  Iter {i+1}/{max_iters}: current={current_reshuffles}, "
                  f"best={best_reshuffles}, improvements={improvements}, "
                  f"time={elapsed:.1f}s")
    
    elapsed = time.time() - start
    print(f"\nFinal: best={best_reshuffles} (Δ={best_reshuffles - baseline}), "
          f"improvements={improvements}, time={elapsed:.1f}s")
    return best_reshuffles


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    max_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    run_sa(split, max_iters=max_iters)
