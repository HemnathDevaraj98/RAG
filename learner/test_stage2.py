
from mp2_rag import load_corpus, chunk_document, CORPUS_DIR

# Test 1: Document loading
documents = load_corpus(CORPUS_DIR)

print("\n========== DOCUMENT LOADING ==========")
print("Total documents:", len(documents))

for doc in documents:
    print("\nSource:", doc["source"])
    print("Title:", doc["title"])
    print("Characters:", len(doc["text"]))

# Test 2: Chunking
print("\n========== DOCUMENT CHUNKING ==========")

total_chunks = 0

for doc in documents:
    chunks = chunk_document(doc)
    total_chunks += len(chunks)

    print(f"\nStory: {doc['title']}")
    print("Chunks:", len(chunks))

    if chunks:
        print("First chunk section:", chunks[0]["section"])
        print("First chunk characters:", len(chunks[0]["text"]))
        print("First chunk preview:", chunks[0]["text"][:150])

        assert all(
            chunk["source"] == doc["source"]
            and chunk["title"] == doc["title"]
            and chunk["text"].strip()
            for chunk in chunks
        )

print("\nTotal chunks generated:", total_chunks)
print("Stage 2 tests completed.")
