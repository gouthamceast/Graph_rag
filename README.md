# Graph RAG

Graph RAG is a lightweight document exploration app that combines entity extraction, graph analysis, and hybrid retrieval to make unstructured text searchable and interpretable.

## What it does

- Accepts text or PDF documents via a Streamlit web interface.
- Extracts named entities from the text using spaCy.
- Builds a graph of entity co-occurrences inside document chunks.
- Detects communities of related entities using Louvain clustering.
- Indexes the document chunks with BM25 and semantic embeddings.
- Answers user questions by ranking relevant chunks with a hybrid retrieval model.

## How it works

1. **Upload document**
   - The app reads either plain text or PDF content.
   - If a PDF is uploaded, text is extracted page by page.

2. **Text processing**
   - `src/processor.py` chunks the document into fixed-size passages.
   - spaCy (`en_core_web_sm`) extracts entities like PERSON, ORG, GPE, PRODUCT, and EVENT.
   - Each chunk becomes a `DocumentChunk` with text and extracted entities.

3. **Graph construction**
   - `src/graph_builder.py` builds a NetworkX graph from chunk entities.
   - Entities appearing together in the same text chunk become connected.
   - Community detection groups related entities into thematic clusters.

4. **Hybrid retrieval**
   - `src/retriever.py` creates a BM25 index and encodes chunks with `sentence-transformers`.
   - User queries are scored by BM25 and semantic similarity.
   - Top relevant chunks are returned for each query.

## Key components

- `app.py`
  - Streamlit UI for file upload, processing, and query-based retrieval.
- `src/processor.py`
  - Text chunking and named entity extraction with spaCy.
- `src/graph_builder.py`
  - Entity co-occurrence graph creation and Louvain community detection.
- `src/retriever.py`
  - Hybrid search using BM25 and sentence embedding similarity.

## Dependencies

The project relies on these main libraries:

- `streamlit` — web interface and app runtime
- `spacy` — NLP and named entity recognition
- `sentence-transformers` — dense text embeddings
- `scikit-learn` — cosine similarity and vector math
- `rank-bm25` — BM25 retrieval scoring
- `networkx` — graph data structure
- `python-louvain` — community detection on graphs
- `PyPDF2` — PDF text extraction
- `numpy` — numeric arrays and vector operations

## Running the app

Install dependencies with the prepared requirements file:

```bash
cd /Users/gouthamchandrasekaran/Coding/Honeywell/Graph_rag
python3 -m pip install -r requirements_final2.txt
```

Then launch the app:

```bash
streamlit run app.py
```

Open the browser at:

```text
http://localhost:8501
```

## Sample app usage

1. Upload a text or PDF file using the file uploader.
2. Wait while the app processes the text, extracts entities, and builds the graph.
3. After indexing completes, enter a question in the query box.
4. Review the top matching chunks on the left and the detected entity communities on the right.

Expected UI behavior:

- A success message appears when indexing is done.
- The retrieval panel shows relevant passages from the document.
- The community panel shows grouped entities from the graph.
- An entity graph visualization appears below the indexing summary.

## Demo file sequence

To walk through the project in a demo, open these files in order:

1. `app.py` — entrypoint and main Streamlit interface.
2. `src/processor.py` — text chunking and entity extraction logic.
3. `src/graph_builder.py` — graph construction and community detection.
4. `src/graph_viz.py` — graph visualization utility.
5. `src/retriever.py` — BM25 + embedding retrieval.

## Notes on `uv` environment

- The project started from a `uv.lock`-derived environment.
- On macOS, GPU/CUDA-only packages such as `cuda-bindings` and `triton` were removed to make the app installable locally.
- `requirements_final2.txt` contains the usable package set for running this app on the current machine.

## Future improvements

- Add richer query-to-community matching.
- Support additional document formats like DOCX.
- Add entity-level explanations and graph visualizations.
- Improve chunking with sentence boundaries instead of fixed-size splits.
