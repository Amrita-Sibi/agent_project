import os
import streamlit as st
from dotenv import load_dotenv

# Import your existing components
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.agents.tool_calling_agent.base import create_tool_calling_agent
from langchain_classic.agents.agent import AgentExecutor
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper

# Load environment variables
load_dotenv()

# --- STREAMLIT UI SETUP ---
st.set_page_config(page_title="Smart Decision Agent", page_icon="🤖")
st.title("🤖 Smart Decision-Making Agent")

# --- INITIALIZE AGENT (Cached to avoid re-loading on every click) ---
@st.cache_resource
def init_agent():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a smart decision-making agent. Rules: 1. Ask ONLY ONE follow-up question. 2. Collect details before web search. 3. Give a clear final recommendation."),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    tavily_search = TavilySearchAPIWrapper(tavily_api_key=os.getenv("TAVILY_API_KEY"))
    search_tool = TavilySearchResults(api_wrapper=tavily_search, max_results=3)
    
    agent = create_tool_calling_agent(llm=llm, tools=[search_tool], prompt=prompt)
    return AgentExecutor(agent=agent, tools=[search_tool], verbose=True,handle_parsing_errors=True)

agent_executor = init_agent()

# --- SESSION STATE FOR CONVERSATION ---
# This replaces your 'conversation = ""' variable
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = ""
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- DISPLAY CHAT HISTORY ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- USER INPUT ---
if user_input := st.chat_input("Type your message here..."):
    # 1. Add user message to UI
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Update the hidden conversation string (your original logic)
    st.session_state.conversation_history += f"\nUser: {user_input}"

    # 3. Generate Agent Response
    with st.chat_message("assistant"):
        with st.status("Thinking...", expanded=False) as status:
            # We pass the full history string just like your loop did
            response = agent_executor.invoke({"input": st.session_state.conversation_history})
            status.update(label="Response ready!", state="complete")
        
        output = response["output"]
        
        # Handle structured output if necessary
        if isinstance(output, list):
            output = "".join(item["text"] for item in output if "text" in item)
            
        st.markdown(output)

    # 4. Save agent response to history
    st.session_state.messages.append({"role": "assistant", "content": output})
    st.session_state.conversation_history += f"\nAgent: {output}"

    # 5. Check for final decision to show a celebration
    if "final decision" in output.lower() or "based on your requirements" in output.lower():
        st.balloons()
        st.success("The agent has reached a final recommendation!")