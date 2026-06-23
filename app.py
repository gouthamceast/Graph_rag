import streamlit as st
from PyPDF2 import PdfReader
from src.processor import process_text
from src.graph_builder import build_entity_graph
from src.retriever import HybridRetriever
from src.graph_viz import graph_to_dot

st.set_page_config(page_title="Graph RAG Explorer", layout="wide")

st.title("📊 Graph RAG Document Platform")


def read_uploaded_file(uploaded_file) -> str:
    file_name = uploaded_file.name.lower()
    uploaded_file.seek(0)

    if file_name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)

    raw = uploaded_file.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="ignore")


uploaded_file = st.file_uploader("Upload a text/PDF document", type=["txt", "pdf"])

if uploaded_file:
    text = read_uploaded_file(uploaded_file)

    if not text.strip():
        st.error("No text could be extracted from the uploaded document. Please try a different file.")
    else:
        with st.spinner("Processing Entities & Building Graph..."):
            chunks = process_text(text)
            graph, communities = build_entity_graph(chunks)
            retriever = HybridRetriever(chunks)

        st.success("Indexing Complete!")
        st.write(f"Processed {len(chunks)} chunks with {graph.number_of_nodes()} extracted entities.")

        if graph.number_of_nodes() > 0:
            st.subheader("Entity Graph")
            dot = graph_to_dot(graph, communities)
            st.graphviz_chart(dot)
        else:
            st.info("No entity graph was built because the document did not contain supported named entities.")

        query = st.text_input("Ask a question about the document:")

        if query:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Hybrid Retrieval (BM25+Dense)")
                results = retriever.retrieve(query)
                if results:
                    for res in results:
                        st.write(f"- {res.content[:200]}...")
                else:
                    st.write("No matching chunks found.")

            with col2:
                st.subheader("Community Graph Analysis")
                st.write(f"Found {len(communities)} thematic communities in text.")
                st.json(communities)
