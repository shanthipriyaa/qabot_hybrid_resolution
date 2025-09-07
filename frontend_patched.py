
import streamlit as st
import requests
import os
from datetime import datetime
from kb_prep import upload_docs

st.set_page_config(page_title="Support System", page_icon="🤖", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(datetime.now().timestamp())
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

st.title("Support System")
st.markdown("Ask your questions or upload documents/images.")

with st.sidebar:
    st.header("Upload Documents/Images")
    uploaded_files = st.file_uploader("Upload files", accept_multiple_files=True,
        type=["pdf","txt","docx","csv","xlsx","jpg","jpeg","png","bmp","tiff"])
    if uploaded_files:
        upload_dir = "./uploads"
        os.makedirs(upload_dir, exist_ok=True)
        new_files = []
        for uploaded_file in uploaded_files:
            file_path = os.path.join(upload_dir, uploaded_file.name)
            if file_path not in st.session_state.uploaded_files:
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                new_files.append(file_path)
                st.session_state.uploaded_files.append(file_path)
        if new_files:
            st.success(f"Uploaded {len(new_files)} new file(s).")
            upload_docs(new_files)

st.header("Chat with Support Agent")
user_input = st.text_input("Your question:", key="user_input")
if st.button("Send"):
    if user_input:
        st.session_state.messages.append({"role":"user","content":user_input})
        try:
            response = requests.post("http://localhost:8000/handle_query",
                json={"message":user_input,"conversation_id":st.session_state.conversation_id,
                      "history":[msg["content"] for msg in st.session_state.messages if msg["role"]=="user"]})
            result = response.json()
            answer = result.get("answer","No response")
            source = result.get("source","Unknown")
            escalation = result.get("escalation")
            st.session_state.messages.append({"role":"assistant","content":f"{answer}\\nSource: {source}"})
            if escalation and escalation.get("status")=="escalated":
                st.session_state.messages.append({"role":"system","content":f"Escalated. Ticket: {escalation.get('ticket')}"})
        except Exception as e:
            st.session_state.messages.append({"role":"assistant","content":f"Error: {e}"})

# Poll agent responses
try:
    agent_responses = requests.get("http://localhost:8000/agent_responses").json()
    if st.session_state.conversation_id in agent_responses:
        agent_reply = agent_responses[st.session_state.conversation_id]["agent_response"]
        st.session_state.messages.append({"role":"agent","content":agent_reply})
        requests.post("http://localhost:8000/clear_agent_response", json={"conv_id": st.session_state.conversation_id})
except:
    pass

for message in st.session_state.messages:
    if message["role"]=="user":
        st.markdown(f"**You**: {message['content']}")
    elif message["role"]=="assistant":
        st.markdown(f"**Assistant**: {message['content']}")
    elif message["role"]=="agent":
        st.markdown(f"**Agent 🧑‍💼**: {message['content']}")
    else:
        st.markdown(f"**System**: {message['content']}")
