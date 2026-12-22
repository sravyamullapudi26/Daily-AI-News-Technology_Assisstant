import streamlit as st
from modules.datetime_utils import format_source_time, sort_articles_by_date
from modules.news_collector import ingest_all
from modules.personalization import rank_articles
from modules.storage import read_json

st.set_page_config(page_title="Dashboard | AI Daily News", page_icon="📰", layout="wide")
if "user" not in st.session_state:
    st.warning("Please sign in from the home page first.")
    st.stop()
user = st.session_state.user

st.title("Your news dashboard")
st.caption(f"Ranked for: {', '.join(user['interests'])}")

if "dashboard_sort" not in st.session_state:
    st.session_state.dashboard_sort = "Latest (Date & Time)"

# Control bar: Refresh button and Sorting selector
col_action, col_sort = st.columns([1, 2])
with col_action:
    refresh_clicked = st.button("Refresh live news", type="primary")

with col_sort:
    selected_sort = st.radio(
        "Sort feed:",
        options=["Latest (Date & Time)", "Recommended for your interests"],
        index=0 if st.session_state.dashboard_sort == "Latest (Date & Time)" else 1,
        horizontal=True,
        key="dashboard_sort_radio",
    )
    st.session_state.dashboard_sort = selected_sort

if refresh_clicked:
    with st.spinner("Checking approved news and research sources…"):
        result = ingest_all()
    if result["added"]:
        st.success(f"Added {result['added']} new records from {result['fetched']} fetched entries.")
        try:
            from modules.notifications import trigger_notifications_for_articles
            users = read_json("users.json", [])
            fresh_articles = read_json("articles.json", [])
            new_notifs = trigger_notifications_for_articles(
                articles=fresh_articles[: max(30, result["added"] * 2)],
                users=users,
                max_age_hours=24.0,
                persist=True,
            )
            user_notifs = [n for n in new_notifs if n.get("user_id") == user.get("id")]
            if user_notifs:
                st.info(f"🔔 Dispatched {len(user_notifs)} new notification(s) matching your domain ({', '.join(user.get('interests', []))}).")
        except Exception:
            pass
    else:
        st.info(f"No new records found. Checked {result['fetched']} feed entries.")
    for error in result["errors"]:
        st.warning(f"A source could not be refreshed: {error}")
    # When user refreshes news, rank latest news first date and time wise
    st.session_state.dashboard_sort = "Latest (Date & Time)"

raw_articles = read_json("articles.json", [])
if st.session_state.dashboard_sort == "Latest (Date & Time)":
    articles = sort_articles_by_date(raw_articles)
    st.caption("⚡ Showing latest news ")
else:
    articles = rank_articles(raw_articles, user["interests"])
    st.caption(f"Showing articles prioritized for your interests: {', '.join(user['interests'])}")

st.caption("Labels: Official announcement = primary company source; Original research preprint = arXiv; Credible reporting = secondary business reporting.")
if not articles:
    st.info("No live news is stored yet. Select ‘Refresh live news’ to collect current articles and research papers.")
for article in articles[:50]:
    with st.container(border=True):
        st.subheader(article["title"])
        st.caption(f"{article['category']} · {article['source']} · {article['verification_status']}")
        st.caption(format_source_time(article))
        st.write(article["summary"])
        st.link_button("View source", article["source_url"])

