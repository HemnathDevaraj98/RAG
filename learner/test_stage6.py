
from mp2_rag import retrieve

test_questions = [
    "How did Sherlock Holmes solve the Red-Headed League case?",
    "How did Dr. Roylott use the snake in the Speckled Band case?",
    "How did Irene Adler outsmart Sherlock Holmes?"
]

for question in test_questions:
    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    results = retrieve(question, top_k=5)

    print("Retrieved chunks:", len(results))

    for index, result in enumerate(results, start=1):
        print(f"\n--- Result {index} ---")
        print("Title:", result["title"])
        print("Source:", result["source"])
        print("Section:", result["section"])
        print("Similarity score:", round(result["score"], 4))
        print("Text:", result["text"][:300])

    assert len(results) > 0, "No results retrieved!"

print("\nAll Stage 6 retrieval tests completed!")
