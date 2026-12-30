# MemoryGraph AI

A GraphRAG prototype that extracts entities and relationships from PDFs, stores them in Neo4j, and answers questions using them.

## How it works
1. PDF text is extracted and split into 4,000-character chunks.
2. Llama 3.1 8B (Groq) extracts entities and relationships.
3. They are stored in Neo4j, and entity names are embedded with all-MiniLM-L6-v2.
4. A question retrieves the closest entities and their direct (1-hop) relationships.
5. The LLM answers from those facts. A Streamlit UI shows the evidence and graph.

## Setup
```bash
cd MemoryGraphAI
pip install -r requirements.txt pandas
streamlit run app.py
```
Create `MemoryGraphAI/.env`:
```
GROQ_API_KEY=...
NEO4J_URI=neo4j+s://...
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
```

## Current limitations
- Only the first 5 chunks of each document are processed.
- Answers have no document or page citations.
- Retrieval is 1-hop only.

## Evaluation (preliminary)
`Comparison_Analysis/run_comparison.py` compares graph and entity-only vector retrieval on a small hand-written graph with TF-IDF embeddings and 9 queries. It does **not** test the app pipeline, the queries were designed around graph traversal, and the two methods use different K values. It should not be read as evidence that one approach is better.

The figures in `Report.pdf` and the paper do not all match the saved results in `comparison_results.json`. A new evaluation is planned.

## Screenshots
<img width="1600" height="664" alt="1" src="https://github.com/user-attachments/assets/3f321601-ca50-45be-95a4-4b1f5161fedb" />

<img width="1498" height="828" alt="2" src="https://github.com/user-attachments/assets/875bc58a-9515-4bcb-838b-5059b0417871" />

<img width="1201" height="591" alt="3" src="https://github.com/user-attachments/assets/409c3919-c0c7-4a8c-b557-dbc2391c5137" />

<img width="1600" height="675" alt="4" src="https://github.com/user-attachments/assets/8c95f19e-4625-4ef8-b33d-97a5ed0b36aa" />

