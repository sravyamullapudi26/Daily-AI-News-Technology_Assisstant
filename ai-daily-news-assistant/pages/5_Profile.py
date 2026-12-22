import streamlit as st
from modules.auth import update_user

INTERESTS = ["Generative AI", "Agentic AI", "Large Language Models", "Machine Learning", "Deep Learning", "Computer Vision", "Natural Language Processing", "AI Research", "Robotics", "AI in Business", "AI Startups", "Cloud AI", "AI Security", "AI Tools and Model Releases"]
st.set_page_config(page_title="Profile | AI Daily News", page_icon="👤", layout="wide")
if "user" not in st.session_state:
    st.warning("Please sign in from the home page first.")
    st.stop()
user = st.session_state.user
st.title("Profile and interests")
with st.form("profile"):
    name = st.text_input("Full name", user["name"])
    profession = st.text_input("Profession", user["profession"])
    interests = st.multiselect("Areas of interest", INTERESTS, default=user["interests"])
    submitted = st.form_submit_button("Save changes")
if submitted:
    try:
        st.session_state.user = update_user(user["id"], name, profession, interests)
        st.success("Profile updated.")
    except ValueError as error:
        st.error(str(error))

