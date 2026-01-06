from fastapi import APIRouter
from pydantic import BaseModel
from src.rag.workflow import WORKFLOW

router = APIRouter()

class QueryRequest(BaseModel):
    question : str

class QueryResponse(BaseModel):
    answer : str


@router.post("/query", response_model = QueryResponse)
def query(payload : QueryRequest):
    answer = WORKFLOW.run(payload.question)
    
    return QueryResponse(answer = answer)


@router.get("/health")
def health():
    return {"status" : "ok"}