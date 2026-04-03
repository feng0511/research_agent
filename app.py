import streamlit as st
from agent.react_agent import ReactAgent

st.title("科研助手")
st.divider()
st.markdown("专注于学术文献检索、科研概念解释、研究建议和代码辅助")

if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "message" not in st.session_state:
    st.session_state["message"] = []

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input()

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    response_content = st.chat_message("assistant").write_stream(
        st.session_state["agent"].execute_stream(prompt)
    )

    st.session_state["message"].append({"role": "assistant", "content": response_content})