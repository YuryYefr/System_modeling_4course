# petri_sim_models.py
"""
PetriSim minimal timed stochastic Petri net simulator + 3 models:
  - Conveyor with 5 devices (task 1 practicum 5)
  - Inventory supermarket (task 4 practicum 5)
  - Primary + auxiliary server model (new task 4)
Run: python petri_sim_models.py
"""

import heapq
import random
import statistics
import time
from collections import defaultdict, namedtuple

random.seed(42)
Event = namedtuple("Event", ["time", "etype", "trans_name", "data"])

# -------------------------
# PetriSim implementation
# -------------------------
class PetriSim:
    def __init__(self):
        self.places = defaultdict(int)       # place_name -> token count
        self.transitions = {}                # name -> {inputs, outputs, guard, delay_fn}
        self.time = 0.0
        self.evq = []                        # event heap: (time, counter, Event)
        self._evc = 0
        self.trace = []

    def add_place(self, pname, tokens=0):
        self.places[pname] = tokens

    def add_transition(self, tname, inputs, outputs, guard=None, delay_fn=None):
        # inputs/outputs are dicts: place -> count
        self.transitions[tname] = {"inputs": dict(inputs), "outputs": dict(outputs),
                                   "guard": guard, "delay_fn": delay_fn}

    def enabled(self, tname):
        t = self.transitions[tname]
        # input tokens sufficient?
        for p,c in t["inputs"].items():
            if self.places.get(p,0) < c:
                return False
        # guard if exists
        if t["guard"] and not t["guard"](self):
            return False
        return True

    def _schedule_completion(self, tname, delay, data=None):
        ev = Event(self.time + delay, "complete", tname, data)
        heapq.heappush(self.evq, (ev.time, self._evc, ev))
        self._evc += 1

    def fire(self, tname, data=None):
        """Consume inputs immediately. If transition timed (delay>0) schedule completion; else produce outputs immediately."""
        if not self.enabled(tname):
            return False
        t = self.transitions[tname]
        for p,c in t["inputs"].items():
            self.places[p] -= c
        # get delay
        delay = 0.0
        if t["delay_fn"]:
            delay = t["delay_fn"]()
            if delay is None:
                delay = 0.0
        if delay <= 0.0:
            for p,c in t["outputs"].items():
                self.places[p] += c
        else:
            # schedule outputs at time+delay by scheduling event referencing transition name
            self._schedule_completion(tname, delay, data)
        return True

    def initialize_immediate(self):
        """Greedily fire immediate transitions (delay_fn is None or returns 0)."""
        fired = True
        while fired:
            fired = False
            for tname in list(self.transitions.keys()):
                t = self.transitions[tname]
                # determine immediacy
                td = t["delay_fn"]
                is_immediate = (td is None)
                if td is not None:
                    # call once to check immediacy - may consume RNG; acceptable for our simple implementation
                    d = td()
                    is_immediate = (d <= 0.0)
                if is_immediate and self.enabled(tname):
                    self.fire(tname)
                    fired = True
                    break

    def run(self, until, record_trace=False, max_events=1_000_000):
        if record_trace:
            self.trace.append((self.time, dict(self.places)))
        # initial immediate transitions
        self.initialize_immediate()
        events = 0
        while self.evq and self.time <= until and events < max_events:
            ttime, _, ev = heapq.heappop(self.evq)
            if ttime > until:
                break
            self.time = ttime
            # apply outputs of completed transition
            tinfo = self.transitions.get(ev.trans_name)
            if tinfo:
                for p,c in tinfo["outputs"].items():
                    self.places[p] += c
            # after completion, try to fire immediate transitions greedily (and allow timed transitions to be fired by fire())
            fired = True
            while fired:
                fired = False
                for tname in list(self.transitions.keys()):
                    if self.enabled(tname):
                        self.fire(tname)
                        fired = True
                        break
            if record_trace:
                self.trace.append((self.time, dict(self.places)))
            events += 1
        self.time = until
        if record_trace:
            self.trace.append((self.time, dict(self.places)))
        return self.trace

# -------------------------
# Distributions (helper)
# -------------------------
def exp_mean(mean):
    return (lambda: random.expovariate(1.0/mean)) if mean>0 else (lambda: 0.0)
def deterministic(val):
    return lambda: val
def uniform(a,b):
    return lambda: random.uniform(a,b)
def normal(mu,sigma):
    return lambda: max(0.0, random.gauss(mu,sigma))

# -------------------------
# Model 1: Conveyor with 5 devices
# -------------------------
def build_conveyor_net(service_mean=1.0):
    """
    Places:
      P0..P5 - positions on conveyor (P0 is arrival position before device1)
      Free1..Free5 - token=1 if device free
      Busy1..Busy5 - token when device busy (consumed on completion)
      Finished - counter of departed items
    Transitions:
      T_take_i: P{i-1} + Free{i} -> Busy{i}  (timed: service)
      T_done_i: Busy{i} -> Free{i} + Finished (immediate)
      T_move_i: P{i-1} -> P{i} (delay 1.0) IF Free{i} == 0
      T_wrap: P5 -> P0 (delay 5.0) IF all Free1..Free5 == 0
    """
    sim = PetriSim()
    sim.add_place("P0", 0)
    for i in range(1,6):
        sim.add_place(f"P{i}", 0)
        sim.add_place(f"Free{i}", 1)
        sim.add_place(f"Busy{i}", 0)
    sim.add_place("Finished", 0)

    svc = exp_mean(service_mean)
    for i in range(1,6):
        sim.add_transition(f"T_take_{i}", inputs={f"P{i-1}":1, f"Free{i}":1}, outputs={f"Busy{i}":1}, delay_fn=svc)
        sim.add_transition(f"T_done_{i}", inputs={f"Busy{i}":1}, outputs={f"Free{i}":1, "Finished":1}, delay_fn=None)

    for i in range(1,6):
        # guard: Free{i} == 0 (device busy)
        def guard_factory(idx):
            return lambda s: (s.places.get(f"Free{idx}",0) == 0)
        sim.add_transition(f"T_move_{i}", inputs={f"P{i-1}":1}, outputs={f"P{i}":1}, guard=guard_factory(i), delay_fn=deterministic(1.0))

    def all_busy_guard(s):
        return all(s.places.get(f"Free{i}",0) == 0 for i in range(1,6))
    sim.add_transition("T_wrap", inputs={"P5":1}, outputs={"P0":1}, guard=all_busy_guard, delay_fn=deterministic(5.0))

    return sim

def simulate_conveyor(sim_time=500.0, arrival_rate=4.0, service_mean=1.0, record_trace=False):
    sim = build_conveyor_net(service_mean=service_mean)
    inter = 1.0/arrival_rate
    t = 0.0
    # schedule exogenous arrivals as events that produce a token in P0 at times t = 0, inter, 2*inter, ...
    while t <= sim_time:
        ev = Event(t, "external", "__arrival__", None)
        heapq.heappush(sim.evq, (ev.time, sim._evc, ev)); sim._evc += 1
        t += inter

    # run custom loop intercepting "__arrival__" events (so we can place tokens into P0)
    if record_trace:
        sim.trace.append((sim.time, dict(sim.places)))
    while sim.evq and sim.time <= sim_time:
        ttime, _, ev = heapq.heappop(sim.evq)
        if ttime > sim_time:
            break
        sim.time = ttime
        if ev.trans_name == "__arrival__":
            sim.places["P0"] += 1
            # try to fire enabled transitions greedily (including timed ones)
            fired = True
            while fired:
                fired = False
                for tname in list(sim.transitions.keys()):
                    if sim.enabled(tname):
                        sim.fire(tname)
                        fired = True
                        break
        else:
            # completion of transition ev.trans_name
            tinfo = sim.transitions.get(ev.trans_name)
            if tinfo:
                for p,c in tinfo["outputs"].items():
                    sim.places[p] += c
                # then greedily fire any enabled transitions
                fired = True
                while fired:
                    fired = False
                    for tname in list(sim.transitions.keys()):
                        if sim.enabled(tname):
                            sim.fire(tname); fired = True; break
        if record_trace:
            sim.trace.append((sim.time, dict(sim.places)))

    # collect simple stats
    finished = sim.places.get("Finished", 0)
    # approximate utilizations: if trace recorded compute proportion Free_i==0 over time
    utilizations = []
    if record_trace and len(sim.trace) > 1:
        # compute busy time for each device over trace
        for i in range(1,6):
            busy_area = 0.0
            last_t = sim.trace[0][0]
            last_busy = 1 - sim.trace[0][1].get(f"Free{i}",1)
            for (t,places) in sim.trace[1:]:
                dt = t - last_t
                busy_area += last_busy * dt
                last_busy = 1 - places.get(f"Free{i}",1)
                last_t = t
            busy_area += last_busy * (sim_time - last_t)
            utilizations.append(busy_area / sim_time)
    else:
        utilizations = [None]*5

    return {"finished": finished, "places": dict(sim.places), "utilizations": utilizations, "trace_len": len(sim.trace)}

# -------------------------
# Model: Inventory (supermarket) using PetriSim-style event scheduling
# -------------------------
def simulate_inventory(sim_time_weeks=52.0, mean_interarrival=0.2, control_level=72, review_period=4.0, reorder_point=18, lead_time=3.0):
    """
    Simulates inventory using event scheduling within a PetriSim-like environment (we reuse a small event queue logic).
    Returns: avg_inventory (sampled at events), unfilled_sales, total_demands, avg_time_between_unfilled (weeks)
    """
    # We'll use an event list for demands, reviews, receipts
    evq = []
    evc = 0
    current_time = 0.0
    inventory = control_level
    on_order = 0
    backorders = 0
    unfilled_times = []
    demand_count = 0

    # schedule first demand
    def next_interarrival(now):
        return now + random.expovariate(1.0/mean_interarrival)
    t = next_interarrival(0.0)
    heapq.heappush(evq, (t, evc, ("demand", None))); evc += 1
    # schedule first review
    heapq.heappush(evq, (review_period, evc, ("review", None))); evc += 1

    inv_samples = []
    while evq:
        time, _, ev = heapq.heappop(evq)
        if time > sim_time_weeks:
            break
        current_time = time
        # sample inventory
        inv_samples.append(inventory)
        typ, data = ev
        if typ == "demand":
            demand_count += 1
            if inventory > 0:
                inventory -= 1
            else:
                # 80% lost sale, 20% backorder
                if random.random() < 0.8:
                    unfilled_times.append(time)
                else:
                    backorders += 1
            # next demand
            heapq.heappush(evq, (next_interarrival(time), evc, ("demand", None))); evc += 1
        elif typ == "review":
            position = inventory + on_order - backorders
            if position <= reorder_point:
                order_qty = control_level - position
                on_order += order_qty
                # schedule receipt after lead_time weeks
                heapq.heappush(evq, (time + lead_time, evc, ("receipt", order_qty))); evc += 1
            # schedule next review
            heapq.heappush(evq, (time + review_period, evc, ("review", None))); evc += 1
        elif typ == "receipt":
            qty = data if data is not None else 0
            inventory += qty
            on_order -= qty
            # fill backorders
            fill = min(backorders, inventory)
            backorders -= fill
            inventory -= fill

    avg_inventory = statistics.mean(inv_samples) if inv_samples else inventory
    avg_time_between_unfilled = None
    if len(unfilled_times) >= 2:
        intervals = [t2 - t1 for t1,t2 in zip(unfilled_times[:-1], unfilled_times[1:])]
        avg_time_between_unfilled = statistics.mean(intervals)
    return {"avg_inventory": avg_inventory, "unfilled_sales": len(unfilled_times),
            "total_demands": demand_count, "avg_time_between_unfilled": avg_time_between_unfilled}

# -------------------------
# Model: Primary + Auxiliary server (Petri net style)
# -------------------------
def build_server_net(mu_primary=1.0, mu_aux=1.0, p_aux=0.3):
    """
    PetriNet where incoming requests are tokens in Arr.
    Two timed transitions with probabilistic selection are modelled by two immediate transitions
    which pick token from Arr according to random draw and start service (timed).
    Places:
       Arr, BusyP, BusyA, Done
    Transitions:
       TakePrimary: Arr->BusyP (timed service)
       CompletePrimary: BusyP->Done (immediate)
       TakeAux: Arr->BusyA (timed)
       CompleteAux: BusyA->Done (immediate)
    Note: probabilities implemented in guards (calls to random.random()) when firing.
    """
    sim = PetriSim()
    sim.add_place("Arr", 0)
    sim.add_place("BusyP", 0)
    sim.add_place("BusyA", 0)
    sim.add_place("Done", 0)

    # guards and service functions:
    def make_guard_primary(p_aux_local):
        return lambda s: (s.places.get("BusyP",0) == 0 and s.places.get("Arr",0) >= 1 and random.random() < (1.0 - p_aux_local))
    def make_guard_aux(p_aux_local):
        return lambda s: (s.places.get("BusyA",0) == 0 and s.places.get("Arr",0) >= 1 and random.random() < p_aux_local)

    svcP = exp_mean(1.0/mu_primary if mu_primary>0 else 1.0)
    svcA = exp_mean(1.0/mu_aux if mu_aux>0 else 1.0)

    sim.add_transition("TakePrimary", inputs={"Arr":1}, outputs={"BusyP":1}, guard=make_guard_primary(p_aux), delay_fn=svcP)
    sim.add_transition("CompletePrimary", inputs={"BusyP":1}, outputs={"Done":1}, delay_fn=None)
    sim.add_transition("TakeAux", inputs={"Arr":1}, outputs={"BusyA":1}, guard=make_guard_aux(p_aux), delay_fn=svcA)
    sim.add_transition("CompleteAux", inputs={"BusyA":1}, outputs={"Done":1}, delay_fn=None)

    return sim

def simulate_server(sim_time=1000.0, arrival_rate=0.9, mu_primary=0.8, mu_aux=1.2, p_aux=0.3):
    sim = build_server_net(mu_primary=mu_primary, mu_aux=mu_aux, p_aux=p_aux)
    # schedule arrival events (Poisson)
    t = 0.0; evc = sim._evc
    while t <= sim_time:
        heapq.heappush(sim.evq, (t, sim._evc, Event(t, "arrival", "__arrival__", None))); sim._evc += 1
        t += random.expovariate(arrival_rate) if arrival_rate>0 else float("inf")

    while sim.evq and sim.time <= sim_time:
        ttime, _, ev = heapq.heappop(sim.evq)
        if ttime > sim_time:
            break
        sim.time = ttime
        if ev.trans_name == "__arrival__":
            sim.places["Arr"] += 1
            # try to fire enabled transitions
            fired = True
            while fired:
                fired = False
                for tname in list(sim.transitions.keys()):
                    if sim.enabled(tname):
                        sim.fire(tname)
                        fired = True
                        break
        else:
            # completion event for transition ev.trans_name
            tinfo = sim.transitions.get(ev.trans_name)
            if tinfo:
                for p,c in tinfo["outputs"].items():
                    sim.places[p] += c
                # after completion, greedily attempt fire
                fired = True
                while fired:
                    fired = False
                    for tname in list(sim.transitions.keys()):
                        if sim.enabled(tname):
                            sim.fire(tname); fired = True; break

    completed = sim.places.get("Done", 0)
    # approximate utilizations by checking Busy places in last snapshot (coarse)
    busyP = sim.places.get("BusyP", 0)
    busyA = sim.places.get("BusyA", 0)
    return {"completed": completed, "busyP_now": busyP, "busyA_now": busyA, "places": dict(sim.places)}

# -------------------------
# Simple verification runs
# -------------------------
def main():
    print("PetriSim simple models verification\n")

    # 1) Conveyor
    print("=== Conveyor (5 devices) ===")
    start = time.time()
    conv = simulate_conveyor(sim_time=500.0, arrival_rate=4.0, service_mean=1.0, record_trace=True)
    elapsed = time.time() - start
    print("Finished items:", conv["finished"])
    print("Example place snapshot keys:", {k:conv["places"].get(k) for k in sorted(conv["places"].keys()) if k.startswith("P") or k.startswith("Free") or k in ("Finished",)})
    print("Estimated utilizations (if trace recorded):", conv["utilizations"])
    print("Trace length:", conv["trace_len"], " (run time {:.2f}s)".format(elapsed))

    # 2) Inventory
    print("\n=== Inventory (supermarket) ===")
    start = time.time()
    inv = simulate_inventory(sim_time_weeks=52.0, mean_interarrival=0.2, control_level=72, review_period=4.0, reorder_point=18, lead_time=3.0)
    elapsed = time.time() - start
    print("Average inventory:", inv["avg_inventory"])
    print("Unfilled (lost) sales:", inv["unfilled_sales"], "Total demands:", inv["total_demands"])
    print("Avg time between unfilled sales (weeks):", inv["avg_time_between_unfilled"])
    print("(run time {:.2f}s)".format(elapsed))

    # 3) Server model
    print("\n=== Server (primary + auxiliary) ===")
    start = time.time()
    serv = simulate_server(sim_time=1000.0, arrival_rate=0.9, mu_primary=0.8, mu_aux=1.2, p_aux=0.3)
    elapsed = time.time() - start
    print("Completed requests:", serv["completed"])
    print("Final places snapshot (BusyP, BusyA, Done):", serv["places"].get("BusyP"), serv["places"].get("BusyA"), serv["places"].get("Done"))
    print("(run time {:.2f}s)".format(elapsed))

    # 4) Mathematical equations for server model
    print("\n=== Mathematical equations (server model) ===")
    print("""
Let λ be the external arrival rate (requests per time unit).
Let p be the probability a request is routed to auxiliary server (p = 0.3).
Let μ_P, μ_A be service rates of primary and auxiliary servers.

Approximate Markovian (M/M/1) equilibrium approximations:
  ρ_P = (1 - p) * λ / μ_P
  ρ_A = p * λ / μ_A

If ρ_P < 1 and ρ_A < 1, expected numbers:
  L_P = ρ_P / (1 - ρ_P)
  L_A = ρ_A / (1 - ρ_A)

Mean waiting times in queue:
  Wq_P = ρ_P / (μ_P * (1 - ρ_P))
  Wq_A = ρ_A / (μ_A * (1 - ρ_A))

Mean response times:
  W_P = Wq_P + 1/μ_P
  W_A = Wq_A + 1/μ_A

Combined expected response:
  W = (1 - p) * W_P + p * W_A
""")

if __name__ == "__main__":
    main()
