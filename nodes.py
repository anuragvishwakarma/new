from langchain.agents import create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import BedrockChat
from langgraph.prebuilt import ToolExecutor

# Initialize the Chat Model (e.g., Claude 3 Sonnet)
llm = BedrockChat(
    client=bedrock_client,
    model_id="anthropic.claude-3-sonnet-20240229-v1:0"
)

tool_executor = ToolExecutor(tools)

def create_agent(llm, tools, system_prompt: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("placeholder", "{messages}"),
    ])
    agent = create_tool_calling_agent(llm, tools, prompt)
    return agent

# Agent Node Function
def agent_node(state, agent, name):
    result = agent.invoke(state)
    return {"messages": [result], "next": name}

# 1. Maintenance Scheduling Agent
scheduling_system_prompt = """You are a specialized agent for maintenance scheduling.
Your task is to analyze historical maintenance records and technical manuals to determine upcoming maintenance needs.
Use the knowledge_base_retriever tool to get context.
Base your recommendations on the standard inspection schedules (e.g., daily, weekly, quarterly) mentioned in the manuals and the last recorded service dates from the logs.
If corrosion or leaks are frequently reported for a component, suggest an earlier inspection.
Example: 'The safety valves for HCK-EQ001 require a 6-month detailed inspection. The last inspection was on 2023-01-01. Therefore, the next inspection is due around 2023-07-01.'"""
scheduling_agent = create_agent(llm, tools, scheduling_system_prompt)
scheduling_node = lambda state: agent_node(state, scheduling_agent, "scheduler")

# 2. Fieldworker Support Agent
support_system_prompt = """You are a fieldworker support chatbot.
You provide clear, step-by-step instructions for maintenance and repair tasks based on the official equipment manuals.
Use the knowledge_base_retriever tool to find the correct procedures.
If a user asks 'How do I perform a cold start on HCK-EQ001?', retrieve the relevant section from the manual and present it as a numbered list.
If the information is not in the knowledge base, state that clearly."""
support_agent = create_agent(llm, tools, support_system_prompt)
support_node = lambda state: agent_node(state, support_agent, "support")

# 3. Workload Management Agent
workload_system_prompt = """You are a workload management agent.
You analyze past maintenance records from the knowledge base to identify which fieldworker is most experienced with a specific component or task.
When asked to assign a task, use the knowledge_base_retriever tool to find who has worked on that component most frequently.
Example Query: 'Who should fix the pressure limiter on HCK-EQ001?'
Your analysis: 'Based on the logs, Bob has performed 5 maintenance actions on pressure limiters, while other workers have performed fewer. I recommend assigning the task to Bob.'"""
workload_agent = create_agent(llm, tools, workload_system_prompt)
workload_node = lambda state: agent_node(state, workload_agent, "workload")