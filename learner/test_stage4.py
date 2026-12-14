from mp2_rag import (
    setup_collection,
    qdrant,
    COLLECTION_NAME,
    EMBEDDING_DIM
)

# Step 1: Create the collection
print("Creating Qdrant collection...")

setup_collection()

# Step 2: Retrieve collection information
print("\nChecking Qdrant collection...")

collection_info = qdrant.get_collection(
    collection_name=COLLECTION_NAME
)

# Step 3: Validate configuration
vector_config = collection_info.config.params.vectors

print("\n========== QDRANT VALIDATION ==========")

print("Collection name:", COLLECTION_NAME)
print("Vector dimensions:", vector_config.size)
print("Distance metric:", vector_config.distance)
print("Stored points:", collection_info.points_count)

assert vector_config.size == EMBEDDING_DIM
assert str(vector_config.distance).upper().endswith("COSINE")

print("\nQdrant collection validation passed!")