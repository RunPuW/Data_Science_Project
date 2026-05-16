from agent.edges import decide_after_grade
from agent.nodes import make_nodes
from agent.state import AgentState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph


def build_agent(retriever, llm):
    rewrite, retrieve, grade, generate = make_nodes(retriever, llm)

    wf = StateGraph(AgentState)
    wf.add_node("rewrite", rewrite)
    wf.add_node("retrieve", retrieve)
    wf.add_node("grade", grade)
    wf.add_node("generate", generate)

    wf.set_entry_point("rewrite")
    wf.add_edge("rewrite", "retrieve")
    wf.add_edge("retrieve", "grade")
    wf.add_edge("generate", END)
    wf.add_conditional_edges(
        "grade",
        decide_after_grade,
        {"generate": "generate", "rewrite": "rewrite"},
    )

    return wf.compile(checkpointer=MemorySaver())
