from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    pdf_dir: str = './data/pdfs'
    extractor: str = 'marker'

    embedding_model: str = 'intfloat/multilingual-e5-base'
    embedding_dim: int = 768
    query_prefix: str = 'query: '
    passage_prefix: str = 'passage: '

    qdrant_url: str = 'http://localhost:6333'
    qdrant_path: str = ''
    collection: str = 'department_materials'

    chunk_max_chars: int = 1000
    chunk_overlap_chars: int = 150
    top_k: int = 6
    score_threshold: float = 0.8
    max_content_chars: int = 5000

    llm_enabled: bool = False
    ollama_url: str = 'http://localhost:11434'
    ollama_model: str = 'qwen2.5:7b'
    llm_temperature: float = 0.2
    lim_num_stx: int = 4096
    llm_timeout_sec: int = 120

@lru_cache
def get_settings() -> Settings:
    return Settings()