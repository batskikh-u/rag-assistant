import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from .chunking import Chunk
from .config import get_settings

_client = None

def get_client() -> QdrantClient:
  global _client
  if _client is None:
    s = get_settings()
    if s.qdrant_path:
      _client = QdrantClient(path=s.qdrant_path)
    else:
      _client = QdrantClient(url=s.qdrant_path)
  return _client

def ensure_collection() -> None:
  s = get_settings()
  client = get_client()
  if not client.collection_exists(s.collection):
    client.create_collection (
      collection_name = s.collection,
      vectors_config = VectorParams(size=s.embedding_dim, distance = Distance.COSINE)
    )
    client.create_payload_index(
      collection_name = s.collection,
      field_name = 'material_id',
      field_schema = PayloadSchemaType.INTEGER
    )

def delete_material(material_id: int) ->None:
  s = get_settings()
  get_client().delete(
    collection_name = s.collection,
    points_selector=FilterSelector (
      filter=Filter(must=[FieldCondition(key='material_id', match = MatchValue(value = material_id))])
    )
  )

def upsert_chunks (material_id: int, title: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
  s = get_settings()
  points = [
    PointStruct(
      id = str(uuid.uuid5(uuid.NAMESPACE_URL, f'material:{material_id}:{chunk.index}')),
      vector = vector,
      payload = {'material_id': material_id,
                 'title': title,
                 'page': chunk.page,
                 'section': chunk.section,
                 'chunk_index':chunk.index,
                 'text': chunk.text}
    )
    for chunk, vector in zip(chunks, vectors)
  ]
  for start in range(0, len(points), 64):
    get_client().upsert(collection_name=s.collection, points=points[start:start+64])

def search(vector: list[float], top_k: int) -> list[dict]:
  s = get_settings()
  result = get_client().query_points(
    collection_name=s.collection,
    query=vector,
    limit=top_k,
    with_payload=True
  )
  return [{'score': point.score, **point.payload} for point in result.points]