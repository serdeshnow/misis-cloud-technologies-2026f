"""Reproducible, time-stepped comparison of Chord and flooding search."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from pathlib import Path
import random


ALGORITHMS = ("Chord", "Ping-pong")
SCENARIOS = ("stable", "churn", "burst")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def undirected_graph(n, rng):
    graph = [set() for _ in range(n)]
    for node in range(n):
        for other in ((node + 1) % n, (node + 2) % n, rng.randrange(n)):
            if node != other:
                graph[node].add(other)
                graph[other].add(node)
    return [tuple(sorted(neighbors)) for neighbors in graph]


def registry_snapshot(ring, active):
    nodes = sorted(active)
    return [ring[node] for node in nodes], nodes


def refresh(node, ring, membership, config):
    identifiers, nodes = membership
    start = bisect_left(identifiers, ring[node])
    size = config["successor_list_size"]
    successors = tuple(nodes[(start + offset) % len(nodes)] for offset in range(1, size + 1))
    space = 1 << config["bit_width"]
    fingers = tuple(
        nodes[bisect_left(identifiers, (ring[node] + (1 << bit)) % space) % len(nodes)]
        for bit in range(config["bit_width"])
    )
    return successors, fingers


def chord_lookup(source, key, holders, ring, active, tables, cfg):
    current = source
    visited = {source}
    hops = messages = latency = 0
    mask = (1 << cfg["bit_width"]) - 1
    while latency <= cfg["lookup_timeout_ms"]:
        if current in holders:
            latency += hops * cfg["link_ms"]
            if latency <= cfg["lookup_timeout_ms"]:
                return True, hops, latency, messages + hops
            break
        remaining = (key - ring[current]) & mask
        successors, fingers = tables[current]
        closer = {
            candidate for candidate in fingers
            if candidate not in visited and 0 < ((ring[candidate] - ring[current]) & mask) < remaining
        }
        next_nodes = sorted(closer, key=lambda neighbor: (ring[neighbor] - ring[current]) & mask, reverse=True)
        next_nodes.extend(neighbor for neighbor in successors if neighbor not in next_nodes and neighbor not in visited)
        for neighbor in next_nodes:
            messages += 1
            visited.add(neighbor)
            if neighbor in active:
                latency += cfg["link_ms"]
                hops += 1
                current = neighbor
                break
            latency += cfg["rpc_timeout_ms"]
            if latency >= cfg["lookup_timeout_ms"]:
                break
        else:
            break
        if latency >= cfg["lookup_timeout_ms"]:
            break
    return False, None, cfg["lookup_timeout_ms"], messages


def ping_pong_lookup(source, holders, neighbors, active, cfg):
    if source in holders:
        return True, 0, 0, 0
    frontier = [(source, None)]
    seen = {source}
    hops = messages = 0
    while frontier and 2 * (hops + 1) * cfg["link_ms"] <= cfg["lookup_timeout_ms"]:
        hops += 1
        next_frontier = []
        found = False
        for current, parent in frontier:
            for neighbor in neighbors[current]:
                if neighbor == parent:
                    continue
                messages += 1
                if neighbor in active and neighbor not in seen:
                    seen.add(neighbor)
                    next_frontier.append((neighbor, current))
                    found |= neighbor in holders
        if found:
            return True, hops, 2 * hops * cfg["link_ms"], messages + hops
        frontier = next_frontier
    return False, None, cfg["lookup_timeout_ms"], messages


def failure_events(scenario, cfg):
    rng = random.Random(cfg["seed"] + 48)
    count = round(cfg["nodes"] * cfg["failure_fraction"])
    nodes = set(range(cfg["nodes"]))
    initial = rng.sample(sorted(nodes), count)
    if scenario == "churn":
        offline = set(initial)
        yield 0, offline, set()
        for second in range(cfg["churn_step_s"], cfg["duration_s"], cfg["churn_step_s"]):
            batch = count if second == cfg["burst_s"] else cfg["churn_batch"]
            returning = set(rng.sample(sorted(offline), batch))
            departing = set(rng.sample(sorted(nodes - offline), batch))
            offline = (offline - returning) | departing
            yield second, departing, returning
    elif scenario == "burst":
        yield cfg["burst_s"], set(initial), set()
        for index, node in enumerate(initial):
            second = cfg["burst_s"] + 6 + index * (cfg["rejoin_s"] - 6) // (count - 1)
            yield second, set(), {node}


def simulate(config, output):
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(config["seed"])
    n = config["nodes"]
    space = 1 << config["bit_width"]
    ring = sorted(rng.sample(range(space), n))
    graph = undirected_graph(n, rng)
    keys = rng.sample(range(space), config["keys"])
    holders = {}
    for key in keys:
        start = bisect_left(ring, key)
        holders[key] = {(start + offset) % n for offset in range(config["replicas"])}
    workload = defaultdict(list)
    for i in range(config["lookups"]):
        second = i * config["duration_s"] // config["lookups"]
        workload[second].append((i, rng.randrange(n), rng.choice(keys)))

    lookup_rows, state_rows, event_rows = [], [], []
    for scenario in SCENARIOS:
        events = defaultdict(list)
        for second, departing, returning in failure_events(scenario, config):
            events[second].append((departing, returning))
        active = set(range(n))
        tables = {}
        for second in range(config["duration_s"]):
            maintenance = churn = 0
            for departing, returning in events[second]:
                active.difference_update(departing)
                active.update(returning)
                for node in departing:
                    tables.pop(node, None)
                churn += len(departing) + len(returning)
                event_rows.append((scenario, second, len(departing), len(returning), len(active)))
            membership = registry_snapshot(ring, active)
            for node in sorted(active):
                if node not in tables or second % config["stabilize_s"] == node % config["stabilize_s"]:
                    tables[node] = refresh(node, ring, membership, config)
                    if second:
                        maintenance += 2
            chord_state = sum(len(set(fingers + successors) - {node})
                              for node, (successors, fingers) in tables.items()) / len(active)
            graph_state = sum(len(graph[node]) for node in active) / len(active)
            state_rows.extend(((scenario, "Chord", second, len(active), chord_state, maintenance, churn),
                               (scenario, "Ping-pong", second, len(active), graph_state, 0, churn)))
            for index, source, key in workload[second]:
                while source not in active:
                    source = (source + 1) % n
                results = (
                    chord_lookup(source, key, holders[key], ring, active, tables, config),
                    ping_pong_lookup(source, holders[key], graph, active, config),
                )
                for algorithm, (ok, hops, latency, messages) in zip(ALGORITHMS, results):
                    lookup_rows.append((scenario, algorithm, index, second, source, key,
                                        int(ok), hops, latency, messages))
    write_csv(output / "lookups.csv",
              ("scenario", "algorithm", "id", "second", "source", "key", "ok", "hops", "latency_ms", "messages"),
              lookup_rows)
    write_csv(output / "state.csv",
              ("scenario", "algorithm", "second", "active", "routing_entries", "maintenance_messages", "churn"),
              state_rows)
    write_csv(output / "events.csv", ("scenario", "second", "left", "joined", "active"), event_rows)
    print(f"{len(lookup_rows):,} measured lookup outcomes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    simulate(json.loads(args.config.read_text()), args.out)
