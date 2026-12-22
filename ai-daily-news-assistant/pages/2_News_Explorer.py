import streamlit as st
from modules.datetime_utils import format_source_time
from modules.storage import read_json

st.set_page_config(page_title="News Explorer | AI Daily News", page_icon="🔎", layout="wide")
if "user" not in st.session_state:
    st.warning("Please sign in from the home page first.")
    st.stop()
st.title("News Explorer")
st.caption("Search the locally stored, attributed news and research collection.")
articles = read_json("articles.json", [])
if not articles:
    st.info("No articles are stored yet. Open Dashboard and select ‘Refresh live news’.")
    st.stop()

sources = sorted({article.get("source", "Unknown") for article in articles})
categories = sorted({article.get("category", "Other") for article in articles})
first, second, third = st.columns([2, 1, 1])
with first:
    query = st.text_input("Search title, excerpt, author, or category", placeholder="e.g. agentic AI, OpenAI, robotics")
with second:
    selected_source = st.selectbox("Source", ["All sources", *sources])
with third:
    selected_category = st.selectbox("Category", ["All categories", *categories])

needle = query.casefold().strip()
filtered = []
for article in articles:
    haystack = " ".join([article.get("title", ""), article.get("summary", ""), article.get("source", ""), article.get("category", ""), " ".join(article.get("authors", []))]).casefold()
    if needle and needle not in haystack:
        continue
    if selected_source != "All sources" and article.get("source") != selected_source:
        continue
    if selected_category != "All categories" and article.get("category") != selected_category:
        continue
    filtered.append(article)

st.caption(f"{len(filtered)} result{'s' if len(filtered) != 1 else ''}" + (f" (displaying top 50)" if len(filtered) > 50 else ""))
if not filtered:
    st.info("No stored news matches these filters. Try a broader search or refresh live news.")
for article in filtered[:50]:
    with st.container(border=True):
        st.subheader(article.get("title", "Untitled"))
        st.caption(f"{article.get('category', 'Other')} · {article.get('source', 'Unknown')} · {article.get('verification_status', 'Status unavailable')}")
        st.caption(format_source_time(article))
        if article.get("authors"):
            st.caption("Authors: " + ", ".join(article["authors"][:6]))
        st.write(article.get("summary") or "The source did not provide an excerpt.")
        action, link = st.columns([1, 3])
        with action:
            if st.button("Ask AI", key=f"ask-{article.get('id')}"):
                st.session_state.selected_article_id = article.get("id")
                st.switch_page("pages/3_Ask_AI.py")
        with link:
            if article.get("source_url"):
                st.link_button("Open original source", article["source_url"])

