# ui.py
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(page_title="AssortTech RAG Chatbot", layout="centered")

st.title("💬 AssortTech RAG Chatbot")
st.write("Ask me anything about AssortTech — powered by Gemini 2.5 Flash and local FAISS retrieval.")

query = st.text_input("Your question:", placeholder="e.g., What services does AssortTech provide?")
if st.button("Ask"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            response = requests.post(API_URL, json={"query": query})
            if response.status_code == 200:
                result = response.json()
                st.subheader("Answer")
                st.write(result["answer"])

                with st.expander("Sources"):
                    for s in result["sources"]:
                        st.markdown(f"- **[idx={s['index']}]** {s['text'][:200]}...")
            else:
                st.error("Failed to connect to backend API.")
