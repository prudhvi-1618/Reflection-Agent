from typing import List, Literal,Sequence
from langchain_core.messages import BaseMessage,HumanMessage
from dotenv import load_dotenv
from langgraph.graph import START,END,MessageGraph
from chains import generation_chain,reflection_chain

load_dotenv()

graph = MessageGraph()

GENERATE = 'generate'
REFLECT = 'reflect'

def generate_node(state):
    res = generation_chain.invoke({
        "messages":state
    })
    return [HumanMessage(content=res.content)]

def reflect_node(state):
    res = reflection_chain.invoke({
        "messages":state
    })

    return [HumanMessage(content=res.content)]

graph.add_node(GENERATE,generate_node)
graph.add_node(REFLECT,reflect_node)

graph.set_entry_point(GENERATE)

def should_continue(state):
    if len(state)>2:
        return END
    return REFLECT



graph.add_conditional_edges(GENERATE,should_continue, path_map={
        "reflect": REFLECT,
        "__end__": END
    })
graph.add_edge(REFLECT,GENERATE)

app = graph.compile()

# print(app.get_graph().draw_mermaid())
# app.get_graph().print_ascii()

res = app.invoke(HumanMessage(content="AI Agents taking over content creation"))

print(res)

for message in res:
    print(message)
    print("\n" + "="*80 + "\n")  
