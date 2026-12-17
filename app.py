import uuid

import streamlit as st

# main.py se agent aur make_plan lete hain (main.py ka RUN section yahan nahi chalta)
from main import agent, make_plan

st.set_page_config(page_title="Student Helper", page_icon="🎓")
st.title("🎓 Student Helper Agent")
st.caption("Class timings, AI terms, study hours aur quiz: sab kuch poochein.")


# ---------------- Session state ----------------
# Streamlit har click par poori script dobara chalata hai,
# isliye chat ki history aur thread_id session_state mein rakhte hain.
if "messages" not in st.session_state:
    st.session_state.messages = []          # screen par dikhane ke liye
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())   # agent ki memory ke liye


def token_stream(prompt: str):
    """Agent ka jawab token by token (typing effect)."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": prompt}]},
        config=config,
        stream_mode="messages",
        version="v2",
    ):
        if chunk["type"] == "messages":
            token, metadata = chunk["data"]
            if metadata.get("langgraph_node") == "model" and token.text:
                yield token.text


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Options")

    if st.button("🆕 Nayi chat"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())   # naya id = fresh memory
        st.rerun()

    st.divider()
    st.subheader("📅 Study Plan banayein")
    plan_request = st.text_input(
        "Kya seekhna hai?",
        value="LangChain basics: 5 topics, 1 hour per topic",
    )
    if st.button("Plan banao"):
        with st.spinner("Plan ban raha hai..."):
            try:
                plan = make_plan(plan_request)
                st.session_state.last_plan = plan
            except Exception as e:
                st.error(f"Plan nahi ban saka: {type(e).__name__}")

    if "last_plan" in st.session_state:
        plan = st.session_state.last_plan
        st.markdown("**Topics:**")
        for i, topic in enumerate(plan.topics, start=1):
            st.write(f"{i}. {topic}")
        col1, col2 = st.columns(2)
        col1.metric("Hours/topic", plan.hours_per_topic)
        col2.metric("Total hours", plan.total_hours)
        st.info(plan.tip)


# ---------------- Chat history dikhana ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- Naya sawal ----------------
if prompt := st.chat_input("Apna sawal likhein..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(token_stream(prompt))
        except Exception as e:
            reply = f"Error aaya: {type(e).__name__}. Thori der baad dobara try karein."
            st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})