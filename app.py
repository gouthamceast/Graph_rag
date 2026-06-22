import streamlit as st
from src.processor import process_text
from src.graph_builder import build_entity_graph
from src.retriever import HybridRetriever

st.set_page_config(page_title="Graph RAG Explorer", layout="wide")

st.title("📊 Graph RAG Document Platform")

uploaded_file = st.file_uploader("Upload a text/PDF document", type=["txt", "pdf"])

if uploaded_file:
    text = uploaded_file.read().decode("utf-8") # Basic text reading
    
    with st.spinner("Processing Entities & Building Graph..."):
        chunks = process_text(text)
        graph, communities = build_entity_graph(chunks)
        retriever = HybridRetriever(chunks)
    
    st.success("Indexing Complete!")
    
    query = st.text_input("Ask a question about the document:")
    
    if query:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Hybrid Retrieval (BM25+Dense)")
            results = retriever.retrieve(query)
            for res in results:
                st.write(f"- {res.content[:200]}...")
                
        with col2:
            st.subheader("Community Graph Analysis")
            # Display community info or graph visualization here
            st.write(f"Found {len(communities)} thematic communities in text.")
            st.json(communities)