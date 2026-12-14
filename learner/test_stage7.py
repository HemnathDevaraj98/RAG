from mp2_rag import answer

test_questions = [
    "How did Sherlock Holmes solve the Red-Headed League case?",
    "What was the exact address of Sherlock Holmes's childhood home?"
]

for question in test_questions:
    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    result = answer(question, k=5)

    print("\nANSWER:")
    print(result["answer"])

    print("\nCITATIONS:")
    for citation in result["citations"]:
        print(citation)

    print("\nLATENCY:")
    print(result["latency_ms"], "ms")