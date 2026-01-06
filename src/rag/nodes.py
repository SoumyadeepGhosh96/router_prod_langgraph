from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import ToolNode
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.state import GraphState
from src.rag.agents import AGENTS


# ---------------- VECTORSTORE ----------------
docs = PyPDFLoader("offer.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=500)
documents = splitter.split_documents(docs)

vectorstore = FAISS.from_documents(documents, AGENTS.embedding)
retriever = vectorstore.as_retriever()


# ---------------- RAG ----------------
def retrieve(state: GraphState):
    messages = state.get("messages", [])
    if not messages:
        return {}

    docs = retriever.invoke(messages[-1].content)
    return {"documents": docs}


def generate(state: GraphState):
    messages = state.get("messages", [])
    documents = state.get("documents", [])

    if not messages or not documents:
        return {}

    answer = AGENTS.rag_chain.invoke(
        {"context": documents, "question": messages[-1].content}
    )

    return {"messages": messages + [AIMessage(content=answer)]}


# ---------------- TOOL AGENT ----------------
def tool_agent(state: GraphState):
    messages = state.get("messages", [])
    if not messages:
        return {}

    response = AGENTS.llm_with_tools.invoke(messages)
    return {"messages": messages + [response]}


tool_node = ToolNode(AGENTS.tool_list)


# ---------------- CHATBOT ----------------
def chatbot(state: GraphState):
    messages = state.get("messages", [])
    if not messages:
        return {}

    answer = AGENTS.chatbot_agent.invoke(messages[-1].content)
    return {"messages": messages + [AIMessage(content=answer)]}


# ---------------- ROUTER (FIXED) ----------------
def router(state: GraphState):
    messages = state.get("messages", [])
    if not messages:
        return "chatbot"

    route = AGENTS.router_agent.invoke(messages)

    return route.datasource
