import json
import re
import networkx as nx
from llama_cpp import Llama

llm = Llama(
    model_path="./models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    n_gpu_layers=-1,
    n_ctx=2048,
    verbose=False,
)

with open("corpus.txt") as f:
    text = f.read()
chunks = [c.strip() for c in text.split("\n") if c.strip()]

SYSTEM = (
    "You extract infrastructure relationships from data-center documents. "
    "You output ONLY JSON triples [\"source\", \"relation\", \"target\"]. "
    "You use ONLY the three relations given and NEVER invent others. "
    "No prose, no markdown fences."
)

def extract_prompt(chunk):
    return f"""Extract relationships from the passage using ONLY these three relations:
- "feeds": power flows from source to the thing it powers (source -> powered thing).
- "cools": cooling or chilled water flows from source to the thing it cools (source -> cooled thing).
- "depends_on": a dependency that is clearly neither power nor cooling.

CRITICAL RULES:
1. Nodes must be named components with an ID like "TX-1", "Chiller-2", "Breaker-7", "R10 through R14", "CRAH-3". Use the SHORTEST form: write "TX-1", not "transformer TX-1"; write "UPS-A", not "uninterruptible power supply UPS-A".
2. NEVER create a node from a concept, category, location, or status. Do NOT extract things like "medium voltage", "IT power paths", "the hall", "nominal battery test". If it has no component ID, it is not a node.
3. When a BREAKER protects or feeds a component, the BREAKER is the source — not the board it is inside. "Within MDB-1, Breaker-7 protects the feed to Chiller-2" means: ["Breaker-7", "feeds", "Chiller-2"].
4. Map every relation onto feeds / cools / depends_on. "protects the feed to", "powers" -> feeds. "provides chilled water to", "supplies", "serves" -> cools.
5. Only extract relationships the passage states. If it states none, output [].

Examples:
"PDU-1 feeds the rack PDUs in R1 through R9." -> [["PDU-1", "feeds", "R1 through R9"]]
"Within MDB-1, Breaker-3 protects the feed to Chiller-1, and Breaker-7 protects the feed to Chiller-2." -> [["Breaker-3", "feeds", "Chiller-1"], ["Breaker-7", "feeds", "Chiller-2"]]
"Chiller-2 provides chilled water through loop B to air handlers CRAH-3 and CRAH-4." -> [["Chiller-2", "cools", "CRAH-3"], ["Chiller-2", "cools", "CRAH-4"]]
"From MSB-1, power passes through transformer TX-1 to UPS-A." -> [["MSB-1", "feeds", "TX-1"], ["TX-1", "feeds", "UPS-A"]]

Passage:
{chunk}"""

all_triples = []
for i, chunk in enumerate(chunks):
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": extract_prompt(chunk)},
        ],
        temperature=0,
    )
    raw = resp["choices"][0]["message"]["content"].strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    triples = []
    for match in re.findall(r"\[[^\[\]]*\]", raw):
        try:
            item = json.loads(match)
            if isinstance(item, list) and len(item) == 3:
                triples.append(item)
        except json.JSONDecodeError:
            continue

    all_triples.extend(triples)
    print(f"chunk {i}: {len(triples)} triples")

ALLOWED = {"feeds", "cools", "depends_on"}
NORMALIZE = {
    "feeds": "feeds", "powers": "feeds", "provides power to": "feeds",
    "protects the feed to": "feeds",
    "cools": "cools", "supplies": "cools", "provides chilled water to": "cools",
    "serves": "cools", "circulates to": "cools",
    "depends on": "depends_on", "depends_on": "depends_on",
}

def expand_node(name):
    """'R10 through R14' -> ['R10','R11','R12','R13','R14']. Anything else -> [name]."""
    m = re.fullmatch(r"R(\d+)\s+through\s+R(\d+)", name.strip())
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        return [f"R{n}" for n in range(lo, hi + 1)]
    return [name]

G = nx.DiGraph()
dropped = []
for t in all_triples:
    if len(t) != 3:
        continue
    src, rel, tgt = (str(x).strip() for x in t)
    rel_norm = NORMALIZE.get(rel.lower().strip(), rel.lower().strip())
    if rel_norm not in ALLOWED:
        dropped.append((src, rel, tgt))
        continue
    for s in expand_node(src):
        for d in expand_node(tgt):
            G.add_edge(s, d, relation=rel_norm)

with open("graph.json", "w") as f:
    json.dump(nx.node_link_data(G), f, indent=2)

print(f"\n{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
for src, tgt, data in G.edges(data=True):
    print(f"  {src} --{data['relation']}--> {tgt}")

if dropped:
    print(f"\n⚠️  dropped {len(dropped)} off-schema triples:")
    for s, r, t in dropped:
        print(f"    {s} --{r}--> {t}")