from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage
import uuid

from src.rag.state import GraphState
from src.rag.nodes import (
    retrieve,
    generate,
    tool_agent,
    chatbot,
    router,
    tool_node,
)


def tool_router(state: GraphState):
    messages = state.get("messages", [])
    if not messages:
        return END

    last = messages[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"

    return END


class AgenticRAGWorkflow:
    def __init__(self):
        self.build()

    def build(self):
        workflow = StateGraph(GraphState)

        workflow.add_node("retrieve_vdb", retrieve)
        workflow.add_node("generate", generate)
        workflow.add_node("tool_agent", tool_agent)
        workflow.add_node("tools", tool_node)
        workflow.add_node("chatbot", chatbot)

        workflow.add_conditional_edges(
            START,
            router,
            {
                "vectorstore": "retrieve_vdb",
                "tool_calls": "tool_agent",
                "chatbot": "chatbot",
            },
        )

        workflow.add_edge("retrieve_vdb", "generate")
        workflow.add_edge("generate", END)
        workflow.add_edge("chatbot", END)

        workflow.add_conditional_edges(
            "tool_agent",
            tool_router,
            {"tools": "tools", END: END},
        )

        workflow.add_edge("tools", "tool_agent")

        self.app = workflow.compile(checkpointer=MemorySaver())

    def run(self, question: str) -> str:
        result = self.app.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
        )

        messages = result.get("messages", [])
        return messages[-1].content if messages else "No response generated"


WORKFLOW = AgenticRAGWorkflow()
