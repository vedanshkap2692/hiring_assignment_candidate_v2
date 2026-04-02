"""
Grid-search over scoring parameters to find the best configuration.
Tests combinations of:
  - Number of presim iterations (3, 4, 5)
  - Hot-stack multiplier (0.5, 1.0, 1.5, 2.0)
  - Dest-stack multiplier (0.0, 0.5, 1.0, 1.5)
  - Seq-gap weight (1.0 = pure gap, 0.5 = blended with height)
"""

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event as EvModel, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")


def load_events(data_dir):
    path = os.path.join(data_dir, "events.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f]


def build_seqs(events_data):
    retrieval_queues = {}
    retrieval_seq = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in retrieval_queues:
                retrieval_queues[cid] = []
            retrieval_queues[cid].append(retrieval_seq)
            retrieval_seq += 1

    placement_seq = {}
    consumed = {}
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

    return retrieval_queues, placement_seq


def compute_hot_stacks(initial_state, seq_dict):
    pos_map = {}
    for entry in initial_state.get("containers", []):
        p = entry["position"]
        key = (p["block"], p["bay"], p["row"])
        if key not in pos_map:
            pos_map[key] = []
        pos_map[key].append((p["tier"], entry["container_id"]))

    hot = {}
    for stack_key, tier_cids in pos_map.items():
        tier_cids.sort()
        if len(tier_cids) <= 1:
            continue
        seqs = [seq_dict.get(cid, NEVER_RETRIEVED) for _, cid in tier_cids]
        inv = 0
        for i in range(len(seqs)):
            if seqs[i] == NEVER_RETRIEVED:
                continue
            for j in range(i + 1, len(seqs)):
                if seqs[j] > seqs[i]:
                    inv += 1
        if inv > 0:
            hot[stack_key] = inv
    return hot


def find_reshuffle_pos(yard, block):
    bi = yard.blocks.get(block)
    if not bi:
        return None
    best_pos = None
    best_h = bi.tiers + 1
    for bay in range(1, bi.bays + 1):
        for row in range(1, bi.rows + 1):
            h = yard.get_stack_height(block, bay, row)
            if h < bi.tiers and h < best_h:
                best_h = h
                best_pos = Position(block, bay, row, h + 1)
    if best_pos is None:
        for bname, binfo in yard.blocks.items():
            if bname == block:
                continue
            for bay in range(1, binfo.bays + 1):
                for row in range(1, binfo.rows + 1):
                    h = yard.get_stack_height(bname, bay, row)
                    if h < binfo.tiers and h < best_h:
                        best_h = h
                        best_pos = Position(bname, bay, row, h + 1)
                if best_pos is not None and best_h <= 1:
                    break
    return best_pos


def do_retrieval(yard, target_id, above, block, seq_dict, dest_stacks=None):
    temp = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        rp = yard.remove_container(cid)
        if rp and info:
            temp.append((cid, info))
    yard.remove_container(target_id)
    for cid, cont in reversed(temp):
        pos = find_reshuffle_pos(yard, block)
        if pos:
            yard.place_container(cont, pos)
            if dest_stacks is not None:
                dk = (pos.block, pos.bay, pos.row)
                dest_stacks[dk] = dest_stacks.get(dk, 0) + 1


def run_presim(yard_layout, initial_state, parsed_events,
               seq_dict, placement_seq, hot_stacks,
               num_iters=3, src_mult=1.0, dst_mult=1.0):
    """Run presim and return total reshuffles."""
    base_hot = dict(hot_stacks)
    current_hot = dict(hot_stacks)

    for iteration in range(num_iters):
        # Reset seq for initial containers
        for entry in initial_state.get("containers", []):
            cid = entry["container_id"]
            if cid in hot_stacks or True:  # always reset
                pass  # seq_dict already has initial values

        yard_sim = YardState(yard_layout)
        yard_sim.load_initial_state(initial_state)
        rsrc = {}
        rdst = {}

        for event in parsed_events:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                cid = event.container_id
                eid = event.event_id
                if eid in placement_seq:
                    seq_dict[cid] = placement_seq[eid]
                elif cid not in seq_dict:
                    seq_dict[cid] = NEVER_RETRIEVED
                my_seq = seq_dict.get(cid, NEVER_RETRIEVED)

                # Compute placement
                best_pos = None
                best_key = (999, 999, float("inf"), 999)
                for block_name, bi in yard_sim.blocks.items():
                    for bay in range(1, bi.bays + 1):
                        for row in range(1, bi.rows + 1):
                            h = yard_sim.get_stack_height(block_name, bay, row)
                            if h >= bi.tiers:
                                continue
                            ri = 0
                            top_seq = NEVER_RETRIEVED
                            for tier in range(1, h + 1):
                                bcid = yard_sim.get_container_at(block_name, bay, row, tier)
                                if bcid:
                                    bs = seq_dict.get(bcid, NEVER_RETRIEVED)
                                    if bs < my_seq:
                                        ri += 1
                                    if tier == h:
                                        top_seq = bs
                            hot = current_hot.get((block_name, bay, row), 0)
                            if h == 0:
                                sg = 0.0
                            elif top_seq >= my_seq:
                                sg = top_seq - my_seq
                            else:
                                sg = float("inf")
                            key = (ri, hot, sg, h)
                            if key < best_key:
                                best_key = key
                                best_pos = Position(block_name, bay, row, h + 1)
                                if ri == 0 and hot == 0 and h == 0:
                                    break
                        else:
                            continue
                        break

                if best_pos is None:
                    # greedy fallback
                    best_h = float("inf")
                    for bn, bi in yard_sim.blocks.items():
                        for b in range(1, bi.bays + 1):
                            for r in range(1, bi.rows + 1):
                                hh = yard_sim.get_stack_height(bn, b, r)
                                if hh < bi.tiers and hh < best_h:
                                    best_h = hh
                                    best_pos = Position(bn, b, r, hh + 1)

                container = event.to_container()
                yard_sim.place_container(container, best_pos)

            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard_sim.get_container_position(event.container_id)
                if pos is None:
                    continue
                above = yard_sim.get_containers_above(event.container_id)
                if above:
                    sk = (pos.block, pos.bay, pos.row)
                    rsrc[sk] = rsrc.get(sk, 0) + len(above)
                    do_retrieval(yard_sim, event.container_id, above,
                                pos.block, seq_dict, rdst)
                else:
                    yard_sim.remove_container(event.container_id)

        # Update hot stacks
        current_hot = dict(base_hot)
        for sk, c in rsrc.items():
            current_hot[sk] = current_hot.get(sk, 0) + int(c * src_mult)
        for sk, c in rdst.items():
            current_hot[sk] = current_hot.get(sk, 0) + int(c * dst_mult)

    # Count total reshuffles from last iteration
    total = sum(rsrc.values())
    return total


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", "train")

    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yard_layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        initial_state = json.load(f)

    events_data = load_events(data_dir)
    retrieval_queues, placement_seq = build_seqs(events_data)

    seq_dict = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = retrieval_queues.get(cid, [])
        seq_dict[cid] = seqs[0] if seqs else NEVER_RETRIEVED

    hot_stacks = compute_hot_stacks(initial_state, seq_dict)

    parsed = []
    for ev in events_data:
        parsed.append(EvModel(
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

    print("Grid search over presim parameters")
    print("=" * 60)

    results = []
    for num_iters in [3, 4, 5]:
        for src_mult in [0.5, 1.0, 1.5, 2.0]:
            for dst_mult in [0.0, 0.5, 1.0, 1.5, 2.0]:
                # Reset seq dict
                sd = dict(seq_dict)
                hs = dict(hot_stacks)
                total = run_presim(yard_layout, initial_state, parsed,
                                   sd, placement_seq, hs,
                                   num_iters, src_mult, dst_mult)
                results.append((total, num_iters, src_mult, dst_mult))
                print(f"  iters={num_iters} src={src_mult:.1f} dst={dst_mult:.1f} "
                      f"→ reshuffles={total}")

    results.sort()
    print("\nTop 10:")
    for total, ni, sm, dm in results[:10]:
        print(f"  {total} reshuffles: iters={ni} src={sm:.1f} dst={dm:.1f}")

    print(f"\nBest: {results[0][0]} (iters={results[0][1]}, "
          f"src={results[0][2]:.1f}, dst={results[0][3]:.1f})")
    print(f"Baseline (3 iter, 1.0/1.0): 1,757")


if __name__ == "__main__":
    main()
