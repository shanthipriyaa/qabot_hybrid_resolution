
import streamlit as st
import requests

st.set_page_config(page_title="Agent Dashboard", page_icon="🧑‍💼", layout="wide")
st.title("Agent Dashboard")

resp = requests.get("http://localhost:8000/agent_queue").json()
tickets = resp.get("tickets", [])

if not tickets:
    st.info("No active escalations.")
else:
    for t in tickets:
        with st.expander(f"Conversation {t['conv_id']} | Severity: {t['severity']}"):
            st.write(f"User Message: {t['user_msg']}")
            st.write(f"Bot Answer: {t['bot_answer']}")
            st.write(f"Reasons: {', '.join(t['reasons'])}")
            response = st.text_area("Your response:", key=f"resp_{t['conv_id']}")
            if st.button("Send Response", key=f"send_{t['conv_id']}"):
                r = requests.post(f"http://localhost:8000/agent_respond/{t['conv_id']}", json={"response":response})
                if r.status_code==200:
                    st.success("Response sent.")
