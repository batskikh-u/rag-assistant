from functools import lru_cache
from sentence_transformers import SentenceTransformer
from .config import get_settings

@lru_cache
def get_model() -> SentenceTransformer:
  model = SentenceTransformer(get_settings().embedding_model)
  model.max_seq_length = 512
  return model

def embed_passages(texts: list[str], batch_size: int = 16) -> list[list[float]]:
  prefix = get_settings().passage_prefix
  vectors = get_model().encode(
    [prefix + text for text in texts],
    batch_size=batch_size,
    normalize_embeddings=True,
    show_progress_bar=False,
  )
  return vectors.tolist()

def embed_query(question: str) -> list[float]:
  prefix = get_settings().query_prefix
  vector = get_model().encode(
    [prefix + question],
    normalize_embeddings=True,
    show_progress_bar=False,
  )[0]
  return vector.tolist()