"""Generate the ten LFR networks and record their planted community counts."""
import csv
from pathlib import Path

import networkx as nx
import numpy as np


def generate():
    for scale, avg, maximum, low, high in [(1, 10, 30, 30, 60), (10, 15, 50, 20, 50)]:
        for base in range(100, 301, 50):
            np.random.seed(2023)
            params = dict(n=base * scale, tau1=2.0, tau2=2.0, mu=0.1,
                          average_degree=avg, max_degree=maximum,
                          min_community=low, max_community=high,
                          max_iters=100000, seed=42)
            graph = nx.generators.community.LFR_benchmark_graph(**params)
            communities = {frozenset(graph.nodes[v]["community"]) for v in graph}
            assert len(graph) == params["n"]
            assert nx.community.is_partition(graph, communities)
            assert all(low <= len(c) <= high for c in communities)
            print(len(graph), len(communities), flush=True)
            yield dict(n=len(graph), community_count=len(communities), edges=graph.size(),
                       networkx_version=nx.__version__, **{k: v for k, v in params.items() if k != "n"})


if __name__ == "__main__":
    rows = list(generate())
    with Path(__file__).with_suffix(".csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
