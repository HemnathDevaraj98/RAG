"""MP2 · Mini-RAG — Starter Template
====================================

You'll build a complete RAG pipeline over the Sherlock Holmes corpus in this
file. Fill in every TODO. The reference solution is ~250 lines, but yours can
be shorter or longer — what matters is that it works end-to-end.

Pipeline you're building:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence (once you've filled in the TODOs):
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any
import time
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from dotenv import load_dotenv
# ─── Configuration ──────────────────────────────────────────────────────
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
EMBEDDING_BATCH_SIZE = 50

load_dotenv()

openai = OpenAI()
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY"),
)


# ─── Step 1: Load the corpus ────────────────────────────────────────────


def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """
    Load all text documents from the corpus directory.

    Returns:
        A list containing source, title and text for each document.
    """

    documents = []

    # Find all text files in sorted order
    for file_path in sorted(corpus_dir.glob("*.txt")):

        # Read the complete document
        text = file_path.read_text(encoding="utf-8").strip()

        # Extract the first non-empty line as the title
        title = next(
            (line.strip() for line in text.splitlines() if line.strip()),
            file_path.stem
        )

        # Store document information
        document = {
            "source": file_path.name,
            "title": title,
            "text": text
        }

        documents.append(document)

    if not documents:
        raise FileNotFoundError(
            f"No .txt documents found in {corpus_dir}"
        )

    return documents

# ─── Step 2: Chunk each document ────────────────────────────────────────


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Split a document into paragraph-aware chunks.

    Each chunk preserves its source, title and section.
    """

    paragraphs = doc["text"].split("\n\n")

    chunks = []
    current_section = "Introduction"
    current_text = []

    def save_chunk():
        """Save accumulated paragraphs as one chunk."""
        if current_text:
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": current_section,
                "text": "\n\n".join(current_text).strip()
            })
            current_text.clear()

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # Skip the document title
        if paragraph == doc["title"]:
            continue

        # Detect short standalone section headings
        is_heading = (
            len(paragraph) <= 90
            and "\n" not in paragraph
            and not paragraph.endswith((".", "?", "!", ":"))
        )

        if is_heading:
            save_chunk()
            current_section = paragraph
            continue

        # Split unusually long paragraphs into overlapping windows
        if len(paragraph) > TARGET_CHUNK_SIZE:
            save_chunk()

            start = 0
            while start < len(paragraph):
                end = start + TARGET_CHUNK_SIZE

                chunks.append({
                    "source": doc["source"],
                    "title": doc["title"],
                    "section": current_section,
                    "text": paragraph[start:end].strip()
                })

                if end >= len(paragraph):
                    break

                start = end - CHUNK_OVERLAP

            continue

        # Pack paragraphs until the target size is reached
        proposed_text = "\n\n".join(current_text + [paragraph])

        if len(proposed_text) > TARGET_CHUNK_SIZE:
            save_chunk()

        current_text.append(paragraph)

    # Save the remaining text
    save_chunk()

    return chunks

# def generate_embeddings(
#     chunks: list[dict[str, Any]]
# ) -> list[dict[str, Any]]:
#     """
#     Generate OpenAI embeddings for document chunks.

#     Returns chunks enriched with their embedding vectors.
#     """

#     if not chunks:
#         raise ValueError("No chunks provided for embedding generation.")

#     enriched_chunks = []

#     # Process chunks in batches
#     for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
#         batch = chunks[
#             start:start + EMBEDDING_BATCH_SIZE
#         ]

#         # Extract text from each chunk
#         texts = [
#             chunk["text"]
#             for chunk in batch
#         ]

#         # Generate embeddings using OpenAI
#         response = openai.embeddings.create(
#             model=EMBEDDING_MODEL,
#             input=texts
#         )

#         # Attach each embedding to its original chunk
#         for chunk, embedding_data in zip(
#             batch,
#             response.data
#         ):
#             enriched_chunk = {
#                 **chunk,
#                 "embedding": embedding_data.embedding
#             }

#             enriched_chunks.append(enriched_chunk)

#     return enriched_chunks

# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(
    texts: list[str]
) -> list[list[float]]:
    """
    Generate embeddings for a list of texts using OpenAI.

    Returns vectors in the same order as the input texts.
    """

    if not texts:
        return []

    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[
            start:start + EMBEDDING_BATCH_SIZE
        ]

        response = openai.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )

        # Preserve the original input order
        sorted_data = sorted(
            response.data,
            key=lambda item: item.index
        )

        batch_embeddings = [
            item.embedding for item in sorted_data
        ]

        all_embeddings.extend(batch_embeddings)

    return all_embeddings


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """
    Create or recreate the Qdrant collection.

    The collection stores 1536-dimensional vectors
    using cosine similarity.
    """

    qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )

    print(
        f"Qdrant collection '{COLLECTION_NAME}' "
        "created successfully."
    )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────


def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        raise ValueError("No chunks available for ingestion.")

    print(f"Generating embeddings for {len(chunks)} chunks...")

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Number of embeddings does not match number of chunks."
        )

    points = []

    for chunk, embedding in zip(chunks, embeddings):
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "source": chunk["source"],
                "title": chunk["title"],
                "section": chunk["section"],
                "text": chunk["text"]
            }
        )
        points.append(point)

    # Upload smaller batches to avoid network write timeouts.
    batch_size = 10
    total = len(points)

    for start in range(0, total, batch_size):
        batch = points[start:start + batch_size]

        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=batch,
            wait=True,
            timeout=120
        )

        print(
            f"Uploaded {min(start + len(batch), total)}/{total} chunks"
        )

    print(f"Successfully uploaded {total} chunks to Qdrant.")



# ─── Step 6: Retrieve ───────────────────────────────────────────────────



def retrieve(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant document chunks from Qdrant
    for a user's question.
    """
    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    # Step 1: Convert the question into an embedding.
    query_embedding = embed_texts([query])[0]

    # Step 2: Search Qdrant using the modern query_points API.
    search_response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        with_payload=True
    )

    # Step 3: Extract matching points.
    retrieved_chunks = []

    for result in search_response.points:
        payload = result.payload or {}

        retrieved_chunks.append({
            "source": payload.get("source", "Unknown"),
            "title": payload.get("title", "Unknown"),
            "section": payload.get("section", "Unknown"),
            "text": payload.get("text", ""),
            "score": result.score
        })

    return retrieved_chunks



# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


# def answer(question: str, k: int = 3) -> dict[str, Any]:
#     """End-to-end: retrieve, format context, call LLM, return result.

#     TODO:
#       - Call retrieve(question, k=k)
#       - Format the retrieved chunks into a context string
#         (include "[Source: <title> — <section>]" before each)
#       - Call openai.chat.completions.create with SYSTEM_PROMPT and the user message
#       - Return dict with: question, answer, citations, latency_ms
#     """
#     # TODO: your code here
#     raise NotImplementedError("Implement answer")
def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call LLM, return result."""

    start_time = time.perf_counter()

    # 1. Retrieve relevant chunks from Qdrant
    retrieved_chunks = retrieve(question, top_k=k)

    # 2. Handle cases where no chunks are retrieved
    if not retrieved_chunks:
        return {
            "question": question,
            "answer": "I could not find relevant information in the provided stories.",
            "citations": [],
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 2)
        }

    # 3. Format retrieved chunks into context
    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"[Source: {chunk['title']} — {chunk['section']}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    # 4. Prepare the user message
    user_message = f"""
    Question:
    {question}

    Retrieved excerpts:
    {context}

    Answer the question using only these excerpts.

    Citation instructions:
    - Cite the story title and section.
    - Use this exact format: [Story Title — Section].
    - Put each citation in separate brackets.
    - Do not cite sources that are not included in the retrieved excerpts.
    """

    # 5. Generate the answer using GPT-4o-mini
    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0
    )

    generated_answer = response.choices[0].message.content.strip()

    # 6. Prepare citation metadata
    # Extract citations actually mentioned in the generated answer
    # Extract citation groups from the generated answer
    citation_pattern = r"\[([^\]]+)\]"
    mentioned_citations = re.findall(
        citation_pattern,
        generated_answer
    )

    citations = []

    for group in mentioned_citations:

        # Split multiple citations separated by semicolons
        individual_citations = group.split(";")

        for mentioned in individual_citations:
            mentioned = mentioned.strip()

            for chunk in retrieved_chunks:

                expected = f"{chunk['title']} — {chunk['section']}"

                if mentioned == expected:

                    citation = {
                        "source": chunk["source"],
                        "title": chunk["title"],
                        "section": chunk["section"]
                    }

                    if citation not in citations:
                        citations.append(citation)

    # 7. Calculate response latency
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # 8. Return the final result
    return {
        "question": question,
        "answer": generated_answer,
        "citations": citations,
        "latency_ms": latency_ms
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
