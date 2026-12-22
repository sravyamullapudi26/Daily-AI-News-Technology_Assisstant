import streamlit as st

from modules.datetime_utils import format_source_time
from modules.rag_pipeline import answer_question
from modules.storage import read_json, write_json

st.set_page_config(page_title="Ask AI | AI Daily News", page_icon="💬", layout="wide")
if "user" not in st.session_state:
    st.warning("Please sign in from the home page first.")
    st.stop()
st.title("Ask AI")
st.caption("Answers retrieve stored source excerpts first. Ollama is used only when it is available; otherwise you still receive cited retrieval results.")
user = st.session_state.user
articles = read_json("articles.json", [])
selected_id = st.session_state.get("selected_article_id")
selected = next((article for article in articles if article.get("id") == selected_id), None)
if selected:
    st.info(f"Article focus: {selected.get('title')}. Answers will focus strictly on this article.")
    if st.button("Clear article focus"):
        st.session_state.pop("selected_article_id", None)
        st.rerun()
if not articles:
    st.info("No news has been stored yet. Refresh live news from the Dashboard first.")
    st.stop()

history = st.session_state.setdefault("chat_messages", [])
for message in history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for citation in message.get("citations", []):
            st.caption(f"{citation.get('source')} · {format_source_time(citation)}")
            if citation.get("source_url"):
                st.link_button("Open cite source", citation["source_url"], key=f"history-{message['id']}-{citation.get('id')}")

question = st.chat_input("Ask about the collected news, research papers, or business updates")
if question:
    history.append({"id": f"q-{len(history)}", "role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant source material…"):
            result = answer_question(question, articles, selected_id)
        st.markdown(result["answer"])
        if not result["used_ollama"]:
            st.caption("Ollama was not available, so this response is a cited retrieval result rather than an AI synthesis.")
        for citation in result["citations"]:
            st.caption(f"{citation.get('source')} · {format_source_time(citation)}")
            if citation.get("source_url"):
                st.link_button("Open cite source", citation["source_url"], key=f"new-{len(history)}-{citation.get('id')}")
    history.append({"id": f"a-{len(history)}", "role": "assistant", "content": result["answer"], "citations": result["citations"]})
    records = read_json("chat_history.json", [])
    records.append({"user_id": user["id"], "question": question, "answer": result["answer"], "article_id": selected_id, "citation_ids": [item.get("id") for item in result["citations"]]})
    write_json("chat_history.json", records[-500:])

