import os
from dotenv import load_dotenv
load_dotenv()

from typing_extensions import Literal
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic import hub

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun


# -------------------------------------------------
# ENV
# -------------------------------------------------
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")


# -------------------------------------------------
# ROUTER SCHEMA
# -------------------------------------------------
class RouteQuery(BaseModel):
    datasource: Literal["vectorstore", "tool_calls", "chatbot"] = Field(
        description="Route user query to vectorstore, tool_calls or chatbot"
    )


# -------------------------------------------------
# AGENT REGISTRY
# -------------------------------------------------
class AgentRegistry:
    def __init__(self):
        self._init_tools()
        self._init_llms()
        self._init_chains()

    # ---------- Tools ----------
    def _init_tools(self):
        self.tavily = TavilySearchResults(max_results=1)

        wiki_api = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=500)
        arxiv_api = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=500)

        self.wiki = WikipediaQueryRun(api_wrapper=wiki_api)
        self.arxiv = ArxivQueryRun(api_wrapper=arxiv_api)

        self.tool_list = [self.tavily, self.wiki, self.arxiv]

    # ---------- LLMs ----------
    def _init_llms(self):
        self.router_llm = ChatOpenAI(model="gpt-5-nano")
        self.chatbot_llm = ChatOpenAI(model="gpt-5-nano")
        self.rag_llm = ChatOpenAI(model="gpt-5-nano")

        # Tool-enabled LLM (IMPORTANT)
        self.llm_with_tools = ChatOpenAI(
            model="gpt-5-nano"
        ).bind_tools(self.tool_list)

        self.embedding = OpenAIEmbeddings(model="text-embedding-3-large")

    # ---------- Chains ----------
    def _init_chains(self):
        # RAG
        rag_prompt = hub.pull("rlm/rag-prompt")
        self.rag_chain = rag_prompt | self.rag_llm | StrOutputParser()

        # Router
        router_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Route the user query to vectorstore, tool_calls or chatbot."),
                ("human", "{question}")
            ]
        )
        self.router_agent = router_prompt | self.router_llm.with_structured_output(RouteQuery)

        # Chatbot
        chatbot_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful assistant."),
                ("human", "{question}")
            ]
        )
        self.chatbot_agent = chatbot_prompt | self.chatbot_llm | StrOutputParser()


AGENTS = AgentRegistry()
