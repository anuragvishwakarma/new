from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage

# Router
def router(state) -> str:
    last_message = state['messages'][-1]
    if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
        # If no tool calls, the agent has finished
        return "END"
    return "tools"

# Graph Definition
graph = StateGraph(AgentState)

graph.add_node("scheduler", scheduling_node)
graph.add_node("support", support_node)
graph.add_node("workload", workload_node)
graph.add_node("tools", lambda state: {"messages": [tool_executor.invoke(state['messages'][-1])]})

# Conditional routing based on user input intent (a simple keyword-based router)
def route_to_agent(state):
    query = state['messages'][-1].content.lower()
    if "schedule" in query or "due" in query or "maintenance" in query:
        return "scheduler"
    elif "how to" in query or "procedure" in query or "fix" in query:
        return "support"
    elif "who should" in query or "assign" in query or "worker" in query:
        return "workload"
    else:
        return "support" # Default to support agent

graph.set_conditional_entry_point(
    route_to_agent,
    {
        "scheduler": "scheduler",
        "support": "support",
        "workload": "workload",
    }
)

# Define edges
graph.add_conditional_edge("scheduler", router, {"END": END, "tools": "tools"})
graph.add_conditional_edge("support", router, {"END": END, "tools": "tools"})
graph.add_conditional_edge("workload", router, {"END": END, "tools": "tools"})
graph.add_edge("tools", END) # After tools are called, the flow ends for this simple example

# Compile the graph
runnable = graph.compile()