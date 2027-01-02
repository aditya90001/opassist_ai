import os
from pathlib import Path
from dotenv import load_dotenv

# Load backend/.env relative to this file so it works from any working directory
load_dotenv(Path(__file__).resolve().parent / ".env")

# Pinecone Serverless Vector DB
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "opsassist-rag-index")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# Legacy ChromaDB settings (kept so old local data is untouched)
CHROMA_PATH = os.getenv("CHROMA_PATH", str(Path(__file__).resolve().parent / "chroma_db"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag-index")

# Neon PostgreSQL & Auth
DATABASE_URL = os.getenv("DATABASE_URL")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = int(os.getenv("JWT_EXPIRE_HOURS", "24"))

# HITL HR Email Escalation (Resend)
RESEND_API_KEY = os.getenv("RESEND_API_KEY", "").strip()
RESEND_FROM = os.getenv("RESEND_FROM", "OpsAssist AI <onboarding@resend.dev>").strip()
HR_EMAIL = os.getenv("HR_EMAIL", "").strip()
BACKEND_PUBLIC_URL = os.getenv("BACKEND_PUBLIC_URL", "http://127.0.0.1:8000").strip().rstrip("/")

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")  # 384-dim vectors via Gemini API
RAG_TOP_K = 4

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
_raw_groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_MODEL = _raw_groq_model if _raw_groq_model.startswith("groq/") else f"groq/{_raw_groq_model}"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# Primary model (Groq) first, followed by optional fallbacks only if their API keys are configured
LLM_MODELS = [GROQ_MODEL]
if GOOGLE_API_KEY:
    LLM_MODELS.append("gemini/gemini-3.5-flash-lite")
if OPENROUTER_API_KEY:
    LLM_MODELS.append("openrouter/nvidia/nemotron-3.5-super-vl")

# Disable LiteLLM's remote cost-map fetch
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


