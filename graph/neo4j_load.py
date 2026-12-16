"""Load the company graph (sector + return-correlation edges) into Neo4j.

    docker run -d --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/quantnews123 neo4j:5
    python graph/neo4j_load.py --as-of 2023-12-28

Schema:
  (:Company {ticker, sector, headlines, avg_sentiment})-[:IN_SECTOR]->(:Sector {name})
  (:Company)-[:CO_MOVES_WITH {weight, kind}]->(:Company)
See graph/queries.cypher for example analyses (peer lookup, sector contagion, PageRank-style centrality).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

from quantnews.features.graph import SECTORS, build_graph

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7687"))
    ap.add_argument("--user", default=os.environ.get("NEO4J_USER", "neo4j"))
    ap.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD", "quantnews123"))
    ap.add_argument("--as-of", default="2023-12-28")
    a = ap.parse_args()

    panel = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    edges = build_graph(panel.pivot(index="date", columns="ticker", values="r1"), pd.Timestamp(a.as_of))
    news = pd.read_parquet(ROOT / "data" / "interim" / "headlines_scored.parquet")
    stats = news.assign(net=news["lo_pos"] - news["lo_neg"]).groupby("ticker").agg(headlines=("net", "size"), avg_sentiment=("net", "mean"))

    driver = GraphDatabase.driver(a.uri, auth=(a.user, a.password))
    with driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        s.run("CREATE CONSTRAINT company_ticker IF NOT EXISTS FOR (c:Company) REQUIRE c.ticker IS UNIQUE")
        rows = [{"ticker": t, "sector": SECTORS.get(t, "Unknown"),
                 "headlines": int(stats.loc[t, "headlines"]) if t in stats.index else 0,
                 "avg_sentiment": float(stats.loc[t, "avg_sentiment"]) if t in stats.index else 0.0}
                for t in sorted(panel["ticker"].unique())]
        s.run("""UNWIND $rows AS r
                 MERGE (c:Company {ticker: r.ticker}) SET c.headlines = r.headlines, c.avg_sentiment = r.avg_sentiment
                 MERGE (s:Sector {name: r.sector}) MERGE (c)-[:IN_SECTOR]->(s)""", rows=rows)
        s.run("""UNWIND $rows AS e
                 MATCH (a:Company {ticker: e.src}), (b:Company {ticker: e.dst})
                 MERGE (a)-[r:CO_MOVES_WITH]->(b) SET r.weight = e.weight, r.kind = e.kind""",
              rows=edges.to_dict("records"))
        n = s.run("MATCH (c:Company) RETURN count(c) AS n").single()["n"]
        m = s.run("MATCH ()-[r:CO_MOVES_WITH]->() RETURN count(r) AS m").single()["m"]
        print(f"loaded {n} companies and {m} edges")
        for rec in s.run("""MATCH (c:Company {ticker: 'NVDA'})-[r:CO_MOVES_WITH]->(p)
                            RETURN p.ticker AS peer, round(r.weight, 3) AS w, r.kind AS kind ORDER BY w DESC LIMIT 5"""):
            print(dict(rec))
    driver.close()


if __name__ == "__main__":
    main()
