import streamlit as st
from backend import runnable  # Import the compiled graph
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="Multi-Agent Maintenance Assistant", layout="wide")
st.title("🔧 Multi-Agent Maintenance Assistant")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input
if prompt := st.chat_input("Ask about maintenance schedules, procedures, or workload..."):
    # Add user message to session state and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Invoke the agent graph
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # The input for our graph is a list of messages
            inputs = {"messages": [HumanMessage(content=prompt)]}
            
            # Stream the final response from the graph
            # The result is in the 'messages' list of the final state
            final_state = runnable.invoke(inputs)
            response_message = final_state['messages'][-1]
            
            # The content could be a string or have tool call info
            if isinstance(response_message.content, str):
                response = response_message.content
            else:
                # Handle complex content if necessary, for now, just format it
                response = str(response_message)
            
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})