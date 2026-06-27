# graph-rag-datacenter

a small graph-RAG pipeline that reads data-center infrastructure docs, builds a dependency graph out of them, and answers root-cause questions like "why did rack R13 alarm?" — all running locally on llama.cpp.

scoped to data-center root-cause analysis. it's a clean fit because the core question — "this rack is overheating, why?" — is inherently multi-hop and crosses subsystems (power, cooling, IT). it also maps to what necora actually does.

the example the whole thing is built around:

```
R13 alarmed → R13 is cooled by CRAH-3 → CRAH-3 runs off Chiller-2 → Chiller-2 is powered through Breaker-7 → Breaker-7 tripped
```

no single document says "Breaker-7 caused R13's alarm." the cause only shows up if you walk the chain. a similarity search on "R13 alarm" grabs the alarm line and never gets to the breaker four hops away. that gap is the entire reason this is a graph problem and not a vector one.

i kept it deliberately small — three relation types, ~30 components, one cascade. 

## building the corpus

there's no clean public dataset of data-center topology + incidents, so the corpus is hand-written — ~16 short paragraphs of fake-but-realistic infra docs and incident-log lines (`corpus.txt`).

two rules i held myself to:

- **write it as prose, not as triples.** the model has to *extract* structure from messy text. 
- **distribute the facts.** no single sentence states a root cause. one line says the rack is hot, a different line says which CRAH cools it, another says which chiller feeds that CRAH, another says which breaker powers the chiller. the cause only emerges from the walk. this is the part that makes graph RAG beat vector search instead of tying it.

i also wrote a couple of distractors in on purpose, such as an independent network-room cooler (CRAC-5) that *isn't* part of the cascade, and a real-but-unrelated issue on the healthy side (a clogged filter on CRAH-2). a good system should walk past those, not blame them.

since i wrote the corpus, i know the correct graph so i can check what the model extracts against ground truth.

## build_graph.py

reads the corpus → asks the model to pull `(source, relation, target)` triples out of each paragraph → assembles them into a networkx directed graph → saves `graph.json`.

the schema is a **closed set of three relations**: `feeds` (power), `cools` (cooling), `depends_on` (generic). a fixed menu instead of letting the model pick its own words, because the point of the graph is to *walk* it — if "cools" shows up as "cools" in one place and "provides cooling to" in another, those become different edge types and the walk silently misses half of them.

edges are stored in the direction things physically flow (breaker → chiller → CRAH → rack). root-cause queries then walk *upstream* against that — so each edge still means exactly what the source doc says, and "trace the cause" is just walking predecessors.

a 7B model needed some wrangling to do this cleanly, and most of the real work is here:

- a **tolerant parser** — the model sometimes returns triples as separate lines instead of one JSON array, so it pulls out each `[...]` individually instead of demanding clean JSON.
- a **schema enforcer** — normalizes off-menu relations (`supplies` → `cools`) back onto the three allowed ones, and drops + logs anything that doesn't fit. the model doesn't get to invent relations.
- **range expansion** — the model extracts `"R10 through R14"` as one node, which makes per-rack questions impossible. so the code expands ranges into individual rack nodes (`R10`...`R14`) after extraction. range-counting is a job for code, not a probabilistic model.

## query.py

takes a question → finds the node it's about → walks upstream → answers.

1. **match** the question to a node. exact match now works because racks are individual nodes (`R13` is real).
2. **walk** upstream from that node (`nx.ancestors`) to collect the dependency chain — the components that could be the cause.
3. **gather events.** the graph gives you *topology* (what depends on what), but the incident-log lines ("Breaker-7 tripped at 02:14") are *events*, not dependencies — they're not in the graph. so it pulls the corpus lines that mention any component in the walked chain. the graph narrows the suspects; the events say what actually went wrong. this is also where the distractors drop out — the A-side gear and CRAC-5 aren't upstream of R13, so their lines never reach the model.
4. **answer.** hand the chain + the events to the model and have it write the root cause and trace it back.

there's also a guard: if the walk comes back empty (e.g. you ask "what depends on Breaker-7?" — a downstream question this tool doesn't do), it refuses and says why instead of letting the model hallucinate a cause from nothing.

## running it

```bash
python3 -m venv venv && source venv/bin/activate
pip install llama-cpp-python huggingface-hub networkx

# model: Qwen2.5-7B-Instruct Q4_K_M (~4.5GB, one file)
hf download bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf --local-dir ./models

python build_graph.py        # corpus.txt -> graph.json
python query.py "Why did rack R13 raise a high-temperature alarm?"
```

model choice was for a 13" M2 / 24GB: Qwen2.5-7B at Q4_K_M runs ~16 tok/s on Metal and is reliable at the "return only JSON" extraction step. 3-4B got too sloppy, 14B+ wasn't worth the slowdown for a corpus this size. no graph-RAG frameworks (GraphRAG, LlamaIndex, etc.) — just networkx + llama-cpp-python, since the point was to build the loop, not import it.

## what it doesn't do

honest about the soft spots:

- **one direction.** it answers "why did X fail?" (walk up), not "what depends on X?" (walk down). the guard makes it say so instead of guessing.
- **one hallucinated edge** survives extraction (`CRAH-3 --cools--> CRAH-4`, from an incident line that names both units together). it doesn't change the answer — the model ignores it — but it's there.
- **extraction is non-deterministic** on a 7B model; specific edges occasionally drop between runs. for production i'd validate critical-path edges against expected topology.
- **no community summarization** (the global-themes half of Microsoft's GraphRAG) — this is local root-cause, so that machinery would've been over-engineering.