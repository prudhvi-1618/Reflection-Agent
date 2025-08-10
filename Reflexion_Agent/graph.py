from typing import List
from langchain_core.messages import BaseMessage,ToolMessage
from langgraph.graph import MessageGraph,END,START

from chains import first_responder_chain,revise_chain
from execute_tools import execute_tools

RESPONDER = 'responder'
REVISOR = 'revisor'
EXECUTE_TOOLS = 'execute_tools'

graph = MessageGraph()

graph.add_node(RESPONDER,first_responder_chain)
graph.add_node(EXECUTE_TOOLS,execute_tools)
graph.add_node(REVISOR,revise_chain)

graph.set_entry_point(RESPONDER)
graph.add_edge(RESPONDER,EXECUTE_TOOLS)
graph.add_edge(EXECUTE_TOOLS,REVISOR)

def event_loop(state:List[BaseMessage]):
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state)
    num_iterations = count_tool_visits
    if num_iterations>2:
        return END
    return EXECUTE_TOOLS

graph.add_conditional_edges(REVISOR,event_loop,path_map={
    "execute_tools":EXECUTE_TOOLS,
    "__end__":END
})

app = graph.compile()

print(app.get_graph().draw_mermaid())

response = app.invoke(
    "Write about how small business can leverage AI to grow"
)

# print(response[-1].tool_calls[0]["args"]["answer"])
print(response, "response")