from mp2_rag import (
    load_corpus,
    chunk_document,
    setup_collection,
    ingest_chunks,
    qdrant,
    CORPUS_DIR,
    COLLECTION_NAME
)

# Step 1: Load documents
documents = load_corpus(CORPUS_DIR)

# Step 2: Generate chunks
all_chunks = []

for doc in documents:
    all_chunks.extend(chunk_document(doc))

print("Documents loaded:", len(documents))
print("Chunks generated:", len(all_chunks))

# Step 3: Create a fresh collection
# This resets the collection, so use only before this test's first ingestion.
print("\nSetting up Qdrant...")
setup_collection()

# Step 4: Ingest chunks
print("\nStarting ingestion...")
ingest_chunks(all_chunks)

# Step 5: Check stored points
collection_info = qdrant.get_collection(
    collection_name=COLLECTION_NAME
)

print("\n========== INGESTION VALIDATION ==========")

print("Collection:", COLLECTION_NAME)
print("Stored points:", collection_info.points_count)

assert collection_info.points_count == len(all_chunks)

# Step 6: Retrieve sample records
records, next_offset = qdrant.scroll(
    collection_name=COLLECTION_NAME,
    limit=3,
    with_payload=True,
    with_vectors=False
)

print("\n========== SAMPLE STORED RECORDS ==========")

for index, record in enumerate(records, start=1):
    print(f"\nRecord {index}")
    print("ID:", record.id)
    print("Source:", record.payload["source"])
    print("Title:", record.payload["title"])
    print("Section:", record.payload["section"])
    print("Text preview:", record.payload["text"][:120])

    assert record.payload["source"]
    assert record.payload["title"]
    assert record.payload["text"]

assert len(records) == 3

print("\nAll ingestion validations passed!")