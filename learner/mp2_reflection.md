# Mini-RAG: Ask Your Documents — Project Reflection

## 1. Project Overview

I developed a Retrieval-Augmented Generation (RAG) application using a collection of five Sherlock Holmes story summaries. The application allows users to ask natural-language questions and receive answers grounded in retrieved document excerpts.

The project uses OpenAI's `text-embedding-3-small` model for generating embeddings, Qdrant Cloud for vector storage and similarity search, and `gpt-4o-mini` for generating answers.

## 2. Implementation

The project was implemented through the following stages:

1. Loaded five text documents from the corpus.
2. Split the documents into section-aware chunks.
3. Generated 1536-dimensional embeddings using OpenAI.
4. Created a Qdrant collection using cosine similarity.
5. Stored 88 document chunks with source, title, section, and text metadata.
6. Implemented semantic retrieval using Qdrant.
7. Generated answers using GPT-4o-mini with retrieved context.
8. Added source citations and response latency tracking.
9. Implemented command-line functionality and validation.

## 3. Testing and Results

The application was tested using two predefined questions and three learner-created questions.

Validation results:

| Question | Source match | Facts matched |
|---|---|---|
| Q1 – Red-Headed League assistant | Pass | 1/5 |
| Q2 – Speckled Band | Pass | 4/6 |
| Q3 – Red-Headed League plan | Pass | 2/3 |
| Q4 – Blue Carbuncle | Pass | 1/3 |
| Q5 – Irene Adler | Pass | 2/3 |

Overall source matching was 5 out of 5 questions.

The learner-created questions achieved 3 out of 3 correct source matches.

## 4. Challenges and Improvements

One challenge was retrieving the most relevant chunks for broad questions. During testing, the initial Red-Headed League question did not retrieve enough information to generate a complete answer.

Rephrasing the question with more specific details improved retrieval and produced a relevant answer with citations.

Another challenge was exact fact matching during validation. Some generated answers were semantically correct but did not contain every expected fact as an exact substring.

Potential improvements include:

- Experimenting with different top-k retrieval values.
- Improving chunk retrieval for multi-section questions.
- Refining expected facts and evaluation methods.
- Adding more documents and test questions.
- Improving citation verification.

## 5. Key Learnings

Through this project, I gained practical experience with:

- Retrieval-Augmented Generation architecture.
- Document loading and text chunking.
- OpenAI embedding generation.
- Vector databases and semantic similarity search.
- Qdrant Cloud integration.
- Context-grounded LLM responses.
- Source citation and validation.
- Measuring application response latency.

## 6. Conclusion

The project successfully demonstrates an end-to-end Mini-RAG pipeline using OpenAI and Qdrant without relying on high-level RAG frameworks.

All five validation questions retrieved their expected source documents. However, exact expected-fact matching was incomplete, indicating opportunities to improve answer coverage and retrieval quality.