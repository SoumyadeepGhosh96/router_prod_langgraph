from typing_extensions import Annotated, TypedDict, List
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage
from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    documents: List[Document]
