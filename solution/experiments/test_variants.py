"""Quick test: does removing the early exit on empty stacks help?"""
import json, os, sys, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Event as EvModel, Position
from src.yard_state import YardState

NEVER_RETRIEVED = float("inf")

def load_all(data_dir):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, "data", "yard_layout.json")) as f:
        yl = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        ist = json.load(f)
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        events_data = [json.loads(line) for line in f]
    return yl, ist, events_data

def build_seqs(events_data, initial_state):
    rq = {}
    rs = 0
    for ev in events_data:
        if ev.get("type") in ("LOAD", "TRUCK_DLVR"):
            cid = ev["container_id"]
            if cid not in rq: rq[cid] = []
            rq[cid].append(rs)
            rs += 1
    ps = {}
    consumed = {}
    for ev in events_data:
        cid = ev["container_id"]
        et = ev.get("type", "")
        if et in ("LOAD", "TRUCK_DLVR"):
            consumed[cid] = consumed.get(cid, 0) + 1
        elif et in ("DISCHARGE", "TRUCK_RECV"):
            nc = consumed.get(cid, 0)
            seqs = rq.get(cid, [])
            ps[ev["event_id"]] = seqs[nc] if nc < len(seqs) else NEVER_RETRIEVED
    sd = {}
    for entry in initial_state.get("containers", []):
        cid = entry["container_id"]
        seqs = rq.get(cid, [])
        sd[cid] = seqs[0] if seqs else NEVER_RETRIEVED
    return rq, ps, sd

def compute_hot(initial_state, sd):
    pm = {}
    for entry in initial_state.get("containers", []):
        p = entry["position"]
        k = (p["block"], p["bay"], p["row"])
        if k not in pm: pm[k] = []
        pm[k].append((p["tier"], entry["container_id"]))
    hs = {}
    for sk, tc in pm.items():
        tc.sort()
        if len(tc) <= 1: continue
        seqs = [sd.get(c, NEVER_RETRIEVED) for _, c in tc]
        inv = sum(1 for i in range(len(seqs)) for j in range(i+1, len(seqs))
                  if seqs[i] != NEVER_RETRIEVED and seqs[j] > seqs[i])
        if inv > 0: hs[sk] = inv
    return hs

def find_rpos(yard, block):
    bi = yard.blocks.get(block)
    if not bi: return None
    bp, bh = None, bi.tiers + 1
    for bay in range(1, bi.bays + 1):
        for row in range(1, bi.rows + 1):
            h = yard.get_stack_height(block, bay, row)
            if h < bi.tiers and h < bh:
                bh = h
                bp = Position(block, bay, row, h + 1)
    return bp

def do_ret(yard, tid, above, block, sd, dst=None):
    temp = []
    for cid in reversed(above):
        info = yard.get_container_info(cid)
        rp = yard.remove_container(cid)
        if rp and info: temp.append((cid, info))
    yard.remove_container(tid)
    for cid, cont in reversed(temp):
        pos = find_rpos(yard, block)
        if pos:
            yard.place_container(cont, pos)
            if dst is not None:
                dk = (pos.block, pos.bay, pos.row)
                dst[dk] = dst.get(dk, 0) + 1

def run_variant(yl, ist, events_data, parsed, rq, ps, sd_base, hs_base,
                no_early_exit=False, extra_hot_dst_mult=1.0):
    """Run a full presim + sim and return reshuffle count."""
    sd = dict(sd_base)
    hs = dict(hs_base)
    base_hs = dict(hs_base)

    # 3 presim iterations
    decisions = {}
    for iteration in range(3):
        for entry in ist.get("containers", []):
            cid = entry["container_id"]
            seqs = rq.get(cid, [])
            sd[cid] = seqs[0] if seqs else NEVER_RETRIEVED

        yard = YardState(yl)
        yard.load_initial_state(ist)
        rsrc, rdst = {}, {}

        for event in parsed:
            if event.type in ("DISCHARGE", "TRUCK_RECV"):
                cid = event.container_id
                eid = event.event_id
                if eid in ps: sd[cid] = ps[eid]
                elif cid not in sd: sd[cid] = NEVER_RETRIEVED
                my_seq = sd.get(cid, NEVER_RETRIEVED)

                best_pos, best_key = None, (999, 999, float("inf"), 999)
                found_early = False
                for bn, bi in yard.blocks.items():
                    if found_early: break
                    for bay in range(1, bi.bays + 1):
                        if found_early: break
                        for row in range(1, bi.rows + 1):
                            h = yard.get_stack_height(bn, bay, row)
                            if h >= bi.tiers: continue
                            ri, top_seq = 0, NEVER_RETRIEVED
                            for tier in range(1, h + 1):
                                bc = yard.get_container_at(bn, bay, row, tier)
                                if bc:
                                    bs = sd.get(bc, NEVER_RETRIEVED)
                                    if bs < my_seq: ri += 1
                                    if tier == h: top_seq = bs
                            hot = hs.get((bn, bay, row), 0)
                            sg = 0.0 if h == 0 else (top_seq - my_seq if top_seq >= my_seq else float("inf"))
                            key = (ri, hot, sg, h)
                            if key < best_key:
                                best_key = key
                                best_pos = Position(bn, bay, row, h + 1)
                                if not no_early_exit and ri == 0 and hot == 0 and h == 0:
                                    found_early = True
                                    break

                container = event.to_container()
                yard.place_container(container, best_pos)
                if iteration == 2:
                    decisions[event.event_id] = best_pos

            elif event.type in ("LOAD", "TRUCK_DLVR"):
                pos = yard.get_container_position(event.container_id)
                if pos is None: continue
                above = yard.get_containers_above(event.container_id)
                if above:
                    sk = (pos.block, pos.bay, pos.row)
                    rsrc[sk] = rsrc.get(sk, 0) + len(above)
                    do_ret(yard, event.container_id, above, pos.block, sd, rdst)
                else:
                    yard.remove_container(event.container_id)

        hs = dict(base_hs)
        for sk, c in rsrc.items():
            hs[sk] = hs.get(sk, 0) + c
        for sk, c in rdst.items():
            hs[sk] = hs.get(sk, 0) + int(c * extra_hot_dst_mult)

    return sum(rsrc.values()), decisions


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base, "data", "train")
    yl, ist, events_data = load_all(data_dir)
    rq, ps, sd = build_seqs(events_data, ist)
    hs = compute_hot(ist, sd)

    parsed = []
    for ev in events_data:
        parsed.append(EvModel(
            event_id=ev["event_id"], timestamp=ev.get("timestamp", ""),
            type=ev["type"], container_id=ev["container_id"],
            size=ev.get("size", 20), weight_class=ev.get("weight_class", "MEDIUM"),
            vessel_id=ev.get("vessel_id", ""),
            port_of_discharge=ev.get("port_of_discharge", ""),
            departure_time=ev.get("departure_time", ""),
        ))

    print("Testing variants on TRAIN data:")
    print("=" * 60)

    # Baseline
    r, _ = run_variant(yl, ist, events_data, parsed, rq, ps, sd, hs,
                       no_early_exit=False, extra_hot_dst_mult=1.0)
    print(f"Baseline (early exit, dst_mult=1.0): {r}")

    # No early exit
    r, _ = run_variant(yl, ist, events_data, parsed, rq, ps, sd, hs,
                       no_early_exit=True, extra_hot_dst_mult=1.0)
    print(f"No early exit, dst_mult=1.0: {r}")

    # Varied dst multipliers
    for dm in [0.5, 1.5, 2.0, 3.0]:
        r, _ = run_variant(yl, ist, events_data, parsed, rq, ps, sd, hs,
                           no_early_exit=False, extra_hot_dst_mult=dm)
        print(f"Early exit, dst_mult={dm}: {r}")

    # No early exit + varied dst
    for dm in [0.5, 1.5, 2.0]:
        r, _ = run_variant(yl, ist, events_data, parsed, rq, ps, sd, hs,
                           no_early_exit=True, extra_hot_dst_mult=dm)
        print(f"No early exit, dst_mult={dm}: {r}")


if __name__ == "__main__":
    main()
