"""Allocate a bounded tree of proposals for one greedy target."""


def plan(root, tails, limit):
    """Pack complete prefixes by increasing depth, then by proposal rank."""
    ids, parents = [root], [-1]
    edges = {}
    previous = [0] * len(tails)
    for level in range(limit - 1):
        for rank, tail in enumerate(tails):
            if level >= len(tail):
                continue
            edge = previous[rank], tail[level]
            if edge not in edges:
                edges[edge] = len(ids)
                ids.append(tail[level])
                parents.append(previous[rank])
            previous[rank] = edges[edge]
            if len(ids) == limit:
                return ids, parents, edges
    return ids, parents, edges


def winning_rank(tails, confirmed, previous):
    """Count only confirmed successors. Keep the previous rank on a tie."""
    best, rank = 0, None
    for i, tail in enumerate(tails):
        length = 0
        for proposal, target in zip(tail, confirmed):
            if proposal != target:
                break
            length += 1
        if length > best or (length == best and length and i == previous):
            best, rank = length, i
    return rank


def generate(query, prompt, count, propose, *, budget=15, backoff=4, eos=()):
    """Return greedy IDs and work counts for a single request.

    query(opcode, ids[, parents]) returns the worker's raw reply words.
    propose(context, depth) returns ranked token sequences *after* the
    known root, which is the last ID in context. It may return no paths.
    """
    if not 1 <= budget <= 15 or not 2 <= backoff <= 64:
        raise ValueError("need 1..15 nodes and 2..64 greedy steps")
    if not prompt or count < 1 or len(prompt) + count > 65536:
        raise ValueError("invalid prompt or output length")
    output = []
    stats = dict(tokens=output, tree_batches=0, routed=0, short=0, bursts=0, greedy_steps=0)
    rank = None
    streak = misses = 0
    cooldown = False
    root, = query(1, prompt)
    while len(output) < count:
        left = count - len(output)
        if left == 1 or root in eos:
            output.append(root)
            break
        if cooldown:
            n = min(backoff, left - 1)
            after = query(4, [root] + [0] * (n - 1))
            if len(after) != n:
                raise ValueError("short greedy reply")
            # Retain exactly the n consumed IDs on commit. The last winner
            # is free when it finishes the request.
            step = [root, *after] if n + 1 == left else [root, *after[:-1]]
            stats["bursts"] += 1
            stats["greedy_steps"] += n
            cooldown = False
        else:
            limit = min(budget, left - 1)
            if misses >= 2 and limit > 1:
                limit = 2
                stats["short"] += 1
            tails = propose([*prompt, *output, root], limit - 1) if limit > 1 else []
            if any(len(tail) > limit - 1 for tail in tails):
                raise ValueError("proposal exceeds requested depth")
            selected = tails
            if streak >= 2 and len(tails) > 1 and rank < len(tails) and tails[rank]:
                selected = [tails[rank]]
                stats["routed"] += 1
            ids, parents, edges = plan(root, selected, limit)
            if any(parent != i - 1 for i, parent in enumerate(parents)):
                scores = query(5, ids, parents)
                if len(scores) != len(ids):
                    raise ValueError("short packed reply")
                stats["tree_batches"] += 1
                node = 0
                path = [root]
                while (node, scores[node]) in edges:
                    node = edges[node, scores[node]]
                    path.append(ids[node])
            else:
                path = ids

            # Packed arithmetic can round differently. Only a serial check
            # can authorize an edge, including after a rank change.
            used, winner = query(6, path)
            if not 1 <= used <= len(path) or (used < len(path) and winner == path[used]):
                raise ValueError("invalid confirmed prefix")
            step = path[:used] + [winner]
            if any(tails):
                hit = winning_rank(tails, step[1:], rank)
                misses = misses + 1 if hit is None else 0
                streak = 0 if hit is None else (streak + 1 if hit == rank else 1)
                rank = hit
                cooldown = misses >= 2

        for token in step:
            output.append(token)
            if token in eos or len(output) == count:
                return stats
        committed = query(3, step)
        if len(committed) != len(step) or list(committed[:-1]) != step[1:]:
            raise ValueError("commit diverged from confirmed path")
        root = committed[-1]
    return stats
