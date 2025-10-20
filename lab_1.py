# simulation.py
import random
import heapq
from collections import deque
import pandas as pd

random.seed(42)

# ---- Event, Entity ----
class Event:
    def __init__(self, time, etype, entity_id, block):
        self.time = time
        self.etype = etype  # "arrival" or "departure"
        self.entity_id = entity_id
        self.block = block
    def __lt__(self, other):
        return self.time < other.time

class Entity:
    _id_counter = 0
    def __init__(self, create_time):
        self.id = Entity._id_counter
        Entity._id_counter += 1
        self.create_time = create_time
        self.times = {}

# ---- Base Block and specific blocks ----
class Block:
    def __init__(self, name="Block"):
        self.name = name
        self.next_blocks = []  # list of (block, prob)
    def add_next(self, block, prob=1.0):
        self.next_blocks.append((block, prob))
    def choose_next(self):
        if not self.next_blocks:
            return None
        if len(self.next_blocks) == 1:
            return self.next_blocks[0][0]
        r = random.random()
        cum = 0.0
        for b, p in self.next_blocks:
            cum += p
            if r <= cum:
                return b
        return self.next_blocks[-1][0]

class Create(Block):
    def __init__(self, interarrival_fn, start_time=0.0, stop_after=None, name="Create"):
        super().__init__(name)
        self.interarrival_fn = interarrival_fn
        self.start_time = start_time
        self.stop_after = stop_after
        self.created = 0

class Process(Block):
    def __init__(self, service_fn, servers=1, name="Process"):
        super().__init__(name)
        self.service_fn = service_fn
        self.servers = max(1, int(servers))
        self.queue = deque()
        self.busy = 0
        # stats
        self.total_busy_time = 0.0
        self.last_event_time = 0.0
        self.processed = 0
        self.total_wait_time = 0.0
        self.area_q = 0.0

    def update_time_stats(self, now):
        dt = now - self.last_event_time
        if dt < 0:
            dt = 0.0
        self.area_q += len(self.queue) * dt
        self.total_busy_time += self.busy * dt
        self.last_event_time = now

    def on_arrival(self, sim, entity, now):
        self.update_time_stats(now)
        if self.busy < self.servers:
            # start service immediately
            self.busy += 1
            service_time = self.service_fn()
            sim.schedule_event(now + service_time, "departure", entity.id, self)
            entity.times[f"{self.name}_start"] = now
        else:
            # enqueue
            self.queue.append(entity)
            entity.times[f"{self.name}_queued"] = now

    def on_departure(self, sim, entity, now):
        self.update_time_stats(now)
        self.processed += 1
        self.busy -= 1
        entity.times[f"{self.name}_end"] = now
        # if queue not empty, take next
        if self.queue:
            next_entity = self.queue.popleft()
            wait = now - next_entity.times.get(f"{self.name}_queued", now)
            self.total_wait_time += wait
            self.busy += 1
            service_time = self.service_fn()
            sim.schedule_event(now + service_time, "departure", next_entity.id, self)
            next_entity.times[f"{self.name}_start"] = now

class Dispose(Block):
    def __init__(self, name="Dispose"):
        super().__init__(name)
        self.finished = 0
        self.total_time = 0.0
    def on_arrival(self, sim, entity, now):
        self.finished += 1
        self.total_time += now - entity.create_time

# ---- Simulation engine ----
class Simulation:
    def __init__(self, end_time=float("inf")):
        self.now = 0.0
        self.event_queue = []
        self.entities = {}
        self.end_time = end_time
        self.blocks = []

    def schedule_event(self, time, etype, entity_id, block):
        if time > self.end_time:
            return
        ev = Event(time, etype, entity_id, block)
        heapq.heappush(self.event_queue, ev)

    def register_block(self, block):
        self.blocks.append(block)

    def run(self):
        # initialize create blocks
        for b in self.blocks:
            if isinstance(b, Create):
                t = max(b.start_time, self.now) + b.interarrival_fn()
                self.schedule_event(t, "arrival", None, b)

        while self.event_queue:
            ev = heapq.heappop(self.event_queue)
            if ev.time > self.end_time:
                break
            self.now = ev.time
            block = ev.block
            if ev.etype == "arrival":
                if isinstance(block, Create):
                    entity = Entity(self.now)
                    self.entities[entity.id] = entity
                    block.created += 1
                    # schedule next creation if not limited
                    if block.stop_after is None or block.created < block.stop_after:
                        tnext = self.now + block.interarrival_fn()
                        self.schedule_event(tnext, "arrival", None, block)
                    # forward to next block immediately
                    nb = block.choose_next()
                    if nb:
                        self.schedule_event(self.now, "arrival", entity.id, nb)
                elif isinstance(block, Process):
                    entity = self.entities[ev.entity_id]
                    block.on_arrival(self, entity, self.now)
                elif isinstance(block, Dispose):
                    entity = self.entities[ev.entity_id]
                    block.on_arrival(self, entity, self.now)
                else:
                    # generic forward
                    entity = self.entities[ev.entity_id]
                    nb = block.choose_next()
                    if nb:
                        self.schedule_event(self.now, "arrival", entity.id, nb)
            elif ev.etype == "departure":
                # departure from a process
                block.on_departure(self, self.entities[ev.entity_id], self.now)
                # forward entity to next block
                nb = block.choose_next()
                if nb:
                    self.schedule_event(self.now, "arrival", ev.entity_id, nb)

        # finalize stats for processes (update residual area/busy until end)
        for b in self.blocks:
            if isinstance(b, Process):
                b.update_time_stats(self.now)

    def collect_stats(self):
        data = {}
        for b in self.blocks:
            if isinstance(b, Process):
                util = (b.total_busy_time / self.now) if self.now > 0 else 0.0
                avg_q = (b.area_q / self.now) if self.now > 0 else 0.0
                avg_wait = (b.total_wait_time / b.processed) if b.processed > 0 else None
                data[b.name] = {"processed": b.processed, "utilization": util, "avg_queue_len": avg_q, "avg_wait": avg_wait}
            if isinstance(b, Dispose):
                data[b.name] = {"finished": b.finished, "avg_time_in_system": (b.total_time / b.finished) if b.finished > 0 else None}
            if isinstance(b, Create):
                data[b.name] = {"created": b.created}
        return data

# ---- Experiment helper ----
def exp_run(arrival_rate=1.0, service_rates=(1.2,1.5,2.0), sim_time=1000.0, servers=(1,1,1)):
    interarrival = lambda: random.expovariate(arrival_rate) if arrival_rate > 0 else float("inf")
    svc_fns = [(lambda r=sr: random.expovariate(r)) for sr in service_rates]

    # create blocks
    cr = Create(interarrival_fn=interarrival, start_time=0.0, name="Create")
    p1 = Process(service_fn=svc_fns[0], servers=servers[0], name="Process1")
    p2 = Process(service_fn=svc_fns[1], servers=servers[1], name="Process2")
    p3 = Process(service_fn=svc_fns[2], servers=servers[2], name="Process3")
    ds = Dispose(name="Dispose")

    # routing: CREATE -> P1 -> P2 -> P3 -> DISPOSE
    cr.add_next(p1, 1.0)
    p1.add_next(p2, 1.0)
    p2.add_next(p3, 1.0)
    p3.add_next(ds, 1.0)

    sim = Simulation(end_time=sim_time)
    for b in (cr, p1, p2, p3, ds):
        sim.register_block(b)

    sim.run()
    stats = sim.collect_stats()

    result = {
        "arrival_rate": arrival_rate,
        "sim_time": sim.now,
        "created": stats["Create"]["created"],
        "finished": stats["Dispose"]["finished"],
        "avg_time_in_system": stats["Dispose"]["avg_time_in_system"]
    }
    for i, name in enumerate(["Process1", "Process2", "Process3"], start=1):
        st = stats[name]
        result[f"P{i}_processed"] = st["processed"]
        result[f"P{i}_util"] = st["utilization"]
        result[f"P{i}_avg_q"] = st["avg_queue_len"]
        result[f"P{i}_avg_wait"] = st["avg_wait"]
    return result

# ---- Main: verification experiments and save results ----
if __name__ == "__main__":
    experiments = []
    params = [
        {"arrival_rate":0.5, "servers":(1,1,1)},
        {"arrival_rate":0.8, "servers":(1,1,1)},
        {"arrival_rate":1.0, "servers":(1,1,1)},
        {"arrival_rate":1.0, "servers":(2,1,1)},
        {"arrival_rate":1.5, "servers":(2,2,1)},
    ]

    for p in params:
        res = exp_run(arrival_rate=p["arrival_rate"], service_rates=(1.2,1.5,2.0), sim_time=2000.0, servers=p["servers"])
        res.update({"servers": str(p["servers"])})
        experiments.append(res)

    df = pd.DataFrame(experiments)
    print(df.to_string(index=False))
    csv_path = "simulation_verification_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[Результати збережено у файлі: {csv_path}]")
