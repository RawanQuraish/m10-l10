"""RAG composer — retrieve → assemble → generate → cite → grounding check.

Per the Evaluation Methodology Rule, the grounding criterion is:
`len(citations) > 0` is required when `answer` is not the empty-
retrieval sentinel. Every cited `chunk_id` must correspond to a
chunk in the top-`k` retrieved from Weaviate.

The generator call uses `do_sample=False` so retrieval and metric
reproducibility hold across runs.
"""
import re
from typing import Tuple

PROMPT_TEMPLATE = """\
You are answering a recipe question. Use ONLY the numbered sources below.
Cite each claim with the source number in square brackets, e.g. [1].
If the sources do not contain the answer, say: I cannot answer this from the available sources.

Sources:
{sources}

Question: {question}
Answer:"""

SENTINEL = "I cannot answer this from the available sources"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def assemble_prompt(question: str, chunks: list[dict]) -> Tuple[str, dict[int, dict]]:
    """Number the retrieved chunks 1..k and substitute into the prompt template.

    Returns (prompt_str, {citation_index: chunk_dict}).
    """

    numbered = {}
    sources = []

    for i, chunk in enumerate(chunks, start=1):
        numbered[i] = chunk
        sources.append(f"[{i}] {chunk['text']}")

    prompt = PROMPT_TEMPLATE.format(
        sources="\n\n".join(sources),
        question=question,
    )

    return prompt, numbered


def extract_citations(answer: str, numbered: dict[int, dict]) -> list[dict]:
    """Pull [N]-style markers from `answer` and resolve to retrieved chunks."""

    citations = []
    seen = set()

    for match in CITATION_PATTERN.finditer(answer):
        index = int(match.group(1))

        if index not in numbered:
            continue

        if index in seen:
            continue

        seen.add(index)

        chunk = numbered[index]

        distance = chunk.get("distance", 1.0)
        score = max(0.0, min(1.0, 1.0 - distance))

        citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "score": score,
            }
        )

    return citations


def compose_rag(question: str, embedder, weaviate_client, generator, k: int = 4) -> dict:
    """Run the four-stage RAG pipeline.

    Returns a dict {"answer": str, "citations": list[dict], "confidence": float}.
    """

    def _sentinel():
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    # 1. Encode the question and query Weaviate with near_vector
    #    (near_text would fail — the class has vectorizer=none).
    #    Weaviate expects a plain list, and .encode() often returns a
    #    numpy array / tensor, so cast explicitly.
    query_vector = list(embedder.encode(question))

    result = (
        weaviate_client.query
        .get("Chunk", ["text", "chunk_id"])
        .with_near_vector({"vector": query_vector})
        .with_limit(k)
        .with_additional(["distance"])
        .do()
    )

    raw_chunks = (
        result.get("data", {})
        .get("Get", {})
        .get("Chunk", [])
    )

    # Normalize Weaviate's nested _additional.distance into a flat
    # "distance" key so extract_citations can read it directly.
    retrieved = []
    for c in raw_chunks:
        additional = c.get("_additional", {}) or {}
        retrieved.append(
            {
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "distance": additional.get("distance", 1.0),
            }
        )

    # 2. Zero retrieved chunks → sentinel.
    if not retrieved:
        return _sentinel()

    # 3. Build the prompt.
    prompt, numbered = assemble_prompt(question, retrieved)

    # 4. Generate deterministically.
    raw = generator(prompt, do_sample=False, max_new_tokens=256)

    # Some generator interfaces return a list of dicts (HF pipeline-style),
    # a dict, or a plain string — normalize to a plain string.
    # NOTE: verify "generated_text" matches your installed transformers
    # version's pipeline output key — some custom wrappers use "text" or
    # "output" instead. Adjust the .get(...) key below if so.
    if isinstance(raw, list):
        raw = raw[0].get("generated_text", "") if raw and isinstance(raw[0], dict) else str(raw[0])
    elif isinstance(raw, dict):
        raw = raw.get("generated_text", "")

    # 5. Resolve citation markers back to retrieved chunks.
    citations = extract_citations(raw, numbered)

    # 6. No resolvable citations → refuse rather than hallucinate.
    if not citations:
        return _sentinel()

    # 7. Confidence = mean citation score, clipped to [0, 1].
    confidence = sum(c["score"] for c in citations) / len(citations)
    confidence = max(0.0, min(1.0, confidence))

    # 8. Final grounded result.
    return {
        "answer": raw,
        "citations": citations,
        "confidence": confidence,
    }