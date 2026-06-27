import sys
import json
import re
import networkx as nx
from llama_cpp import Llama

with open("graph.json") as f:
    G = nx.node_link_graph(json.load(f))

with open("corpus.txt") as f:
    corpus_lines = [ln.strip() for ln in f if ln.strip()]

llm = Llama(
    model_path="./models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    n_gpu_layers=-1,
    n_ctx=2048,
    verbose=False,
)

question = sys.argv[1] if len(sys.argv) > 1 else "Why did rack R13 raise a high-temperature alarm?"

matched = [n for n in G.nodes()
           if re.search(r"\b" + re.escape(n) + r"\b", question, re.IGNORECASE)]

if not matched:
    print(f"Could not find a known component in: {question!r}")
    print(f"Known components: {', '.join(sorted(G.nodes()))}")
    sys.exit(0)

print(f"question is about: {', '.join(matched)}")

upstream = set(matched)
for n in matched:
    upstream |= nx.ancestors(G, n)
sub = G.subgraph(upstream).copy()

# --- guard: refuse on empty retrieval instead of letting the model hallucinate ---
# if the upstream walk found no dependency chain, we have no grounded facts to reason
# from. answering anyway invites confabulation (observed: a "what depends on X" query
# returned an empty chain and the model invented a cause). so we stop and say so.
if sub.number_of_edges() == 0:
    print("\n--- answer ---")
    print(f"No upstream dependency chain found for {', '.join(matched)}.")
    print("This tool traces root causes by walking UPSTREAM dependencies "
          "(answering 'why did X fail?'). It does not trace downstream impact "
          "('what depends on X?'). If nothing is upstream of the component, "
          "there is no causal chain to reason over, so no answer is generated.")
    sys.exit(0)

chain_components = set(sub.nodes())
events = [line for line in corpus_lines
          if any(re.search(r"\b" + re.escape(c) + r"\b", line) for c in chain_components)]

chain_text = "\n".join(f"{u} --{d['relation']}--> {v}" for u, v, d in sub.edges(data=True))
events_text = "\n".join(events)

SYSTEM = (
    "You are a data-center incident root-cause assistant. "
    "You are given a dependency subgraph and event facts from logs. "
    "Use ONLY these facts. Identify the single most likely root cause and trace the "
    "causal chain from the symptom back to it. Be concise."
)

user_prompt = f"""Question: {question}

Dependency facts ("A --feeds--> B" = B depends on A for power; "A --cools--> B" = B depends on A for cooling):
{chain_text}

Event facts from the incident logs:
{events_text}

Identify the root cause and explain the chain from the symptom to that cause."""

resp = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt},
    ],
    temperature=0,
)
answer = resp["choices"][0]["message"]["content"].strip()

print("\n--- retrieved chain (walked upstream from the symptom) ---")
print(chain_text)
print("\n--- retrieved events ---")
print(events_text)
print("\n--- answer ---")
print(answer)