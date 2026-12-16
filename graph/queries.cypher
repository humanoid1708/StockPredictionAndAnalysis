// 1. Strongest peers of a company
MATCH (c:Company {ticker: 'NVDA'})-[r:CO_MOVES_WITH]->(p:Company)
RETURN p.ticker, r.weight, r.kind ORDER BY r.weight DESC LIMIT 5;

// 2. Sector-level news tone (headline-weighted average LoRA sentiment)
MATCH (c:Company)-[:IN_SECTOR]->(s:Sector)
RETURN s.name AS sector, sum(c.headlines) AS headlines,
       round(sum(c.avg_sentiment * c.headlines) / sum(c.headlines), 4) AS tone
ORDER BY tone DESC;

// 3. Two-hop contagion paths: who is exposed if a bank gets bad news?
MATCH path = (:Company {ticker: 'C'})-[:CO_MOVES_WITH*1..2]->(x:Company)
WHERE x.ticker <> 'C'
RETURN DISTINCT x.ticker, length(path) AS hops ORDER BY hops LIMIT 15;

// 4. Hubs: companies most other companies co-move with (in-degree centrality)
MATCH (c:Company)<-[r:CO_MOVES_WITH]-()
RETURN c.ticker, count(r) AS in_degree, round(sum(r.weight), 2) AS strength
ORDER BY strength DESC LIMIT 10;

// 5. Cross-sector edges (diversification blind spots)
MATCH (a:Company)-[r:CO_MOVES_WITH]->(b:Company),
      (a)-[:IN_SECTOR]->(sa), (b)-[:IN_SECTOR]->(sb)
WHERE sa <> sb AND r.weight > 0.6
RETURN a.ticker, sa.name, b.ticker, sb.name, round(r.weight, 3) AS w ORDER BY w DESC;
