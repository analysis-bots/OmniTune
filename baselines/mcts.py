import json, math, random
from dataclasses import dataclass, field
from itertools import product
from .scorer import predicate_distance, refined_sql


@dataclass
class Node:
    bounds: tuple
    blocked: set = field(default_factory=set)
    visits: int = 0
    total: float = 0.0
    children: list | None = None

    @property
    def capacity(self):
        return math.prod(b - a for a, b in self.bounds)

    def split(self):
        # Partition the largest remaining domain. Break ties by predicate order.
        i = max(
            range(len(self.bounds)), key=lambda j: self.bounds[j][1] - self.bounds[j][0]
        )
        a, b = self.bounds[i]
        assert b - a > 1
        mid = (a + b) // 2
        self.children = [
            Node(
                self.bounds[:i] + ((lo, hi),) + self.bounds[i + 1 :],
                {p for p in self.blocked if lo <= p[i] < hi},
            )
            for lo, hi in ((a, mid), (mid, b))
        ]

    def child(self, rng):
        if self.children is None:
            self.split()
        valid = [c for c in self.children if c.capacity > len(c.blocked)]
        unvisited = [c for c in valid if not c.visits]
        if unvisited:
            return rng.choice(unvisited)

        def ucb(c):
            return c.total / c.visits + math.sqrt(
                2.0 * math.log(self.visits) / c.visits
            )

        rng.shuffle(valid)
        return max(valid, key=ucb)

    def rollout(self, rng):
        if 2 * len(self.blocked) >= self.capacity:
            available = [
                p
                for p in product(*(range(lo, hi) for lo, hi in self.bounds))
                if p not in self.blocked
            ]
            return rng.choice(available)
        while True:
            point = tuple(rng.randrange(lo, hi) for lo, hi in self.bounds)
            if point not in self.blocked:
                return point


def reward(score):
    if score.feasible:
        return 0.5 + 0.5 / (1.0 + score.distance)
    return 0.5 * max(0.0, 1.0 - score.deviation)


def encode(values):
    return json.dumps(values, separators=(",", ":"))


def trajectory(scorer, seed, run=1, block="primary", cap=100):
    rng = random.Random(seed)
    domains = [
        sorted(d, key=lambda v: (predicate_distance(v, orig), v))
        if isinstance(orig, tuple)
        else d
        for d, orig in zip(scorer.domains, scorer.orig)
    ]
    initial = tuple(d.index(o) for d, o in zip(domains, scorer.orig))
    root = Node(tuple((0, len(d)) for d in domains), {initial})
    assert root.capacity == scorer.spec["nominal_grid_size"] and root.capacity > cap
    best = scorer.score_values(scorer.orig)
    assert not best.feasible
    best_values = scorer.orig
    best_step = 0
    rows = []
    for t in range(1, cap + 1):
        path = [root]
        node = root
        while True:
            node = node.child(rng)
            path.append(node)
            if not node.visits:
                break
        point = node.rollout(rng)
        assignment = tuple(d[i] for d, i in zip(domains, point))
        score = scorer.score_values(assignment)
        r = reward(score)
        assert 0 <= r <= 1
        for n in path:
            assert point not in n.blocked
            n.blocked.add(point)
            n.visits += 1
            n.total += r
        if score.rank() < best.rank():
            best = score
            best_values = assignment
            best_step = t
        rows.append(
            dict(
                block=block,
                task=scorer.task_id,
                family=scorer.task_id.rsplit("_", 1)[0],
                run=run,
                seed=seed,
                step=t,
                depth=len(path) - 1,
                partition=encode(node.bounds),
                assignment=encode(assignment),
                success=int(score.feasible),
                deviation=score.deviation,
                distance=score.distance,
                reward=r,
                incumbent_step=best_step,
                incumbent_assignment=encode(best_values),
                incumbent_success=int(best.feasible),
                incumbent_distance=best.distance,
                incumbent_deviation=best.deviation,
                sql=refined_sql(scorer.template, assignment),
            )
        )
    assert len(root.blocked) == cap + 1 and root.visits == cap
    return rows
