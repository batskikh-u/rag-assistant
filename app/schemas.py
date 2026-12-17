from typing import Literal
from pydantic import BaseModel, Field

Mode = Literal['explain', 'hint']

class IndexStatus(BaseModel):
  material_id: int
  status: Literal['queued', 'processing', 'done', 'error', 'unknown']
  chunks: int = 0
  error: str | None = None

class SearchRequest(BaseModel):
  question: str = Field(min_length=2, max_lenght=1000)
  top_k: int = Field(default=6, ge=1, le=20)

class Hit(BaseModel):
  score: float
  material_id: int
  title: str
  page: int
  section: str
  text: str
  above_threshold: bool

class QueryRequest(BaseModel):
  question: str = Field(min_length = 3, max_lenght=1000)
  mode: Mode = 'explain'

class QuerySource(BaseModel):
  material_id: int
  page: int
  fragment: str

class QueryResponse(BaseModel):
  answer: str | None
  sources: list[QuerySource]