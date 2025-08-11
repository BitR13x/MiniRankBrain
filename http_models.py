from pydantic import BaseModel
from typing import List

# Request/Response schemas
class QueryRequest_directory(BaseModel):
    query: str
    path: str
    top_k: int = 3

class QueryResponse(BaseModel):
    query: str
    results: List[str]


class QueryRequest_files(BaseModel):
    query: str
    top_k: int = 3