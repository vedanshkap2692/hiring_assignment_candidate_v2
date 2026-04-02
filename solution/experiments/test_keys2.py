"""
Test: additional key variations, focusing on improving test performance.
Now running directly through the strategy's _compute_placement with
the pre-simulation already incorporated.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.models import Event, Position
from src.yard_state import YardState
from src.event_reader import read_events
from solution.strategy import SmartStackStrategy, NEVER_RETRIEVED


def test_variant(data_dir, variant_name, key_fn):
    layout_path = os.path.join(os.path.dirname(data_dir), "yard_layout.json")
    initial_state_path = os.path.join(data_dir, "initial_state.json")

    with open(layout_path) as f:
        yard_layout = json.load(f)
    with open(initial_state_path) as f:
        initial_state = json.load(f)
    events = read_events(os.path.join(data_dir, "events.jsonl"))

    os.environ["DATA_DIR"] = data_dir

    strategy = SmartStackStrategy()
    strategy.initialize(yard_layout, initial_state)

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    total_reshuffles = 0
    total_retrievals = 0

    for event in events:
        if event.type in ("DISCHARGE", "TRUCK_RECV"):
            container = event.to_container()
            cid = event.container_id
            eid = event.event_id
            if eid in strategy._placement_seq:
                strategy._seq[cid] = strategy._placement_seq[eid]
            elif cid not in strategy._seq:
                strategy._seq[cid] = NEVER_RETRIEVED
            my_seq = strategy._seq.get(cid, NEVER_RETRIEVED)

            best_pos = None
            best_key = None

            for block_name, bi in yard.blocks.items():
                for bay in range(1, bi.bays + 1):
                    for row in range(1, bi.rows + 1):
                        h = yard.get_stack_height(block_name, bay, row)
                        if h >= bi.tiers:
                            continue
                        ri = 0
                        top_seq = NEVER_RETRIEVED
                        min_seq_below = NEVER_RETRIEVED
                        max_seq_below = -1.0
                        for tier in range(1, h + 1):
                            below_cid = yard.get_container_at(block_name, bay, row, tier)
                            if below_cid:
                                below_seq = strategy._seq.get(below_cid, NEVER_RETRIEVED)
                                if below_seq < my_seq:
                                    ri += 1
                                if below_seq < min_seq_below:
                                    min_seq_below = below_seq
                                if below_seq != NEVER_RETRIEVED and below_seq > max_seq_below:
                                    max_seq_below = below_seq
                                if tier == h:
                                    top_seq = below_seq
                        hot = strategy._hot_stacks.get((block_name, bay, row), 0)
                        if h == 0:
                            seq_gap = 0.0
                        elif top_seq >= my_seq:
                            seq_gap = top_seq - my_seq
                        else:
                            seq_gap = float("inf")

                        key = key_fn(ri, hot, h, seq_gap, min_seq_below, max_seq_below, my_seq, top_seq)
                        if best_key is None or key < best_key:
                            best_key = key
                            best_pos = Position(block_name, bay, row, h + 1)

            if best_pos is None:
                best_pos = Position("B01", 1, 1, 1)
            yard.place_container(container, best_pos)

        elif event.type in ("LOAD", "TRUCK_DLVR"):
            total_retrievals += 1
            pos = yard.get_container_position(event.container_id)
            if pos is None:
                continue
            above = yard.get_containers_above(event.container_id)
            total_reshuffles += len(above)
            if above:
                _do_retrieval(yard, event.container_id, above, pos.block)
            else:
                yard.remove_container(event.container_id)
            strategy.on_container_retrieved(event.container_id, pos, len(above))

    print(f"{variant_name}: R/R = {total_reshuffles/total_retrievals:.4f} ({total_reshuffles}/{total_retrievals})")


def _do_retrieval(yard, target_id, above, block):
    temp_containers = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        removed_pos = yard.remove_container(cid)
        if removed_pos and info:
            temp_containers.append((cid, info))
    yard.remove_container(target_id)
    for cid, cont in reversed(temp_containers):
        reposition = _find_reshuffle_position(yard, block, cont)
        if reposition:
            yard.place_container(cont, reposition)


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

    INF = float("inf")

    configs = {
        "baseline (ri,hot,gap,h)":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, hot, gap, h),
        "ri,hot,gap,h,minsq":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, hot, gap, h, -minsq if minsq != INF else -INF),
        "ri,hot,gap,h,-maxsq":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, hot, gap, h, -maxsq),
        "ri,min(hot,1),gap,h":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, min(hot, 1), gap, h),
        "ri,min(hot,3),gap,h":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, min(hot, 3), gap, h),
        "ri,hot>2,gap,h":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, 1 if hot > 2 else 0, gap, h),
        "ri,hot,gap*h,h":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, hot, gap * max(h,1), h),
        "ri,hot,h+gap/1000,gap":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, hot, h + (gap / 10000 if gap != INF else 999), gap),
        "ri,hot,0.5*gap+0.5*h,h":
            lambda ri, hot, h, gap, minsq, maxsq, my, top: (ri, hot, gap/10000.0 + h if gap != INF else 999 + h),
    }

    for name, fn in configs.items():
        test_variant(data_dir, name, fn)
