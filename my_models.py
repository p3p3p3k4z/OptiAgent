from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from my_keys import GEMINI_API_KEY, HF_TOKEN

# Constantes de modelos por si necesitas cambiarlos rápidamente
GEMINI_FLASH = "gemini-3.1-flash-lite"
GROQ_LLAMA3 = "llama-3.1-70b-versatile"
COHERE_COMMAND = "command-r7b-12-2024"

# Diccionario de modelos de embeddings y sus dimensiones
EMBEDDING_MODELS_INFO = {
    "Gemini": {
        "models/gemini-embedding-001": 768,
        "models/gemini-embedding-2-preview": 768,
        "models/gemini-embedding-2": 768
    },
    "HuggingFace": {
        "intfloat/multilingual-e5-small": 384,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-m3": 1024,
        "sentence-transformers/all-mpnet-base-v2": 768,
        "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": 384,
        "intfloat/multilingual-e5-base": 768,
        "avsolatorio/GIST-small-Embedding-v0": 384,
        "jinaai/jina-embeddings-v2-small-en": 512
    }
}

def get_llm(provider: str):
    """Fábrica de LLMs dinámicos según el proveedor."""
    if provider == "Groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=GROQ_LLAMA3, temperature=0.2)
    elif provider == "Cohere":
        from langchain_cohere import ChatCohere
        return ChatCohere(model=COHERE_COMMAND, temperature=0.2)
    else:
        # Por defecto Gemini
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=GEMINI_FLASH, temperature=0.2)

def get_embeddings_model(provider: str, model_name: str = None):
    """
    Fábrica de modelos de embeddings.
    Si no se provee model_name, se elige el primero del proveedor por defecto.
    """
    if not model_name:
        model_name = list(EMBEDDING_MODELS_INFO[provider].keys())[0]
        
    if provider == "HuggingFace":
        if not HF_TOKEN:
            raise ValueError("Se requiere HF_TOKEN en .env para usar Hugging Face Embeddings.")
        return HuggingFaceEmbeddings(
            model_name=model_name
        )
    else:
        # Por defecto Gemini
        if not GEMINI_API_KEY:
            raise ValueError("Se requiere GEMINI_API_KEY en .env para generar los embeddings del FAISS.")
        return GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=GEMINI_API_KEY)
