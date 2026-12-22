from __future__ import annotations

import streamlit as st

from modules.auth import authenticate, register_user
from modules.storage import ensure_data_files

st.set_page_config(page_title="AI Daily News", page_icon="🧠", layout="wide")
ensure_data_files()

INTERESTS = ["Generative AI", "Agentic AI", "Large Language Models", "Machine Learning", "Deep Learning", "Computer Vision", "Natural Language Processing", "AI Research", "Robotics", "AI in Business", "AI Startups", "Cloud AI", "AI Security", "AI Tools and Model Releases"]

def login(user: dict) -> None:
    st.session_state.user = user
    st.rerun()

def render_auth() -> None:
    st.title("🧠 AI Daily News & Technology Assistant")
    st.caption("A local, source-first news assistant for AI and technology learners.")
    sign_in, sign_up = st.tabs(["Sign in", "Create account"])
    with sign_in:
        with st.form("login"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        if submitted:
            user = authenticate(email, password)
            if user:
                login(user)
            else:
                st.error("Email or password is incorrect.")
    with sign_up:
        with st.form("register"):
            name = st.text_input("Full name")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password", help="At least 8 characters")
            profession = st.text_input("Profession", placeholder="Student, developer, researcher…")
            interests = st.multiselect("Areas of interest", INTERESTS)
            submitted = st.form_submit_button("Create account", use_container_width=True)
        if submitted:
            try:
                login(register_user(name, email, password, profession, interests))
            except ValueError as error:
                st.error(str(error))

if "user" not in st.session_state:
    render_auth()
else:
    user = st.session_state.user
    st.title(f"Welcome back, {user['name']} 👋")
    st.info("The dashboard foundation is ready. Use the pages in the sidebar to explore the local MVP.")
    st.page_link("pages/1_Dashboard.py", label="Open your dashboard", icon="📰")
    if st.button("Log out"):
        del st.session_state.user
        st.rerun()

