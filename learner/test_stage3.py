from mp2_rag import (
    load_corpus,
    chunk_document,
    generate_embeddings,
    CORPUS_DIR
)

# Step 1: Load documents
documents = load_corpus(CORPUS_DIR)

# Step 2: Generate chunks
all_chunks = []

for doc in documents:
    chunks = chunk_document(doc)
    all_chunks.extend(chunks)

print("Documents loaded:", len(documents))
print("Total chunks:", len(all_chunks))

# Step 3: Generate embeddings
print("\nGenerating embeddings...")

embedded_chunks = generate_embeddings(all_chunks)

# Step 4: Validate embeddings
print("\n========== EMBEDDING VALIDATION ==========")

print("Total embedded chunks:", len(embedded_chunks))

for index, chunk in enumerate(embedded_chunks[:3]):
    vector = chunk["embedding"]

    print(f"\nChunk {index + 1}")
    print("Source:", chunk["source"])
    print("Section:", chunk["section"])
    print("Vector dimensions:", len(vector))
    print("First 5 values:", vector[:5])

    assert len(vector) == 1536
    assert all(isinstance(value, (int, float)) for value in vector)

assert len(embedded_chunks) == len(all_chunks)

print("\nAll embedding validations passed!")