import random


def propose(rng, values, scorer):
    """Choose one coordinate uniformly, then one legal single edit uniformly."""
    idx = rng.randrange(len(values))
    current = values[idx]
    if isinstance(current, tuple):
        cats = scorer.spec["refinable_predicates"][idx]["domain"]["categories"]
        moves = [c for c in cats if len(current) > 1 or c not in current]
        if not moves:
            return values
        val = tuple(sorted(set(current) ^ {rng.choice(moves)}))
    else:
        options = scorer.domains[idx]
        pos = options.index(current)
        moves = options[max(0, pos - 1) : pos] + options[pos + 1 : pos + 2]
        val = rng.choice(moves) if moves else current
    return values[:idx] + (val,) + values[idx + 1 :]


def hill_trace(scorer, seed, cap):
    rng = random.Random(seed)
    current = best_values = scorer.orig
    cur_score = best = scorer.score_values(current)
    misses = 0
    trace = []
    for step in range(1, cap + 1):
        restart = misses >= 5
        if restart:
            nxt = tuple(rng.choice(d) for d in scorer.domains)
        else:
            nxt = propose(rng, current, scorer)
        score = scorer.score_values(nxt)
        if restart or score.rank() < cur_score.rank():
            current, cur_score, misses = nxt, score, 0
        else:
            misses += 1
        if score.rank() < best.rank():
            best, best_values = score, nxt
        trace.append((nxt, score, best_values, best, restart))
    return trace
