"""
app/config.py - Configuration Management
=========================================

This file: Loads environment variables safely with type checking

WHY SEPARATE CONFIG FILE?
✓ Single source of truth for settings
✓ Type safety (Pydantic validates)
✓ Easy to switch dev/prod configs
✓ IDE auto-completion (settings.GEMINI_API_KEY shows available options)
✓ Clear what environment variables are required

HOW IT WORKS:
.env file → Pydantic Settings → Type-checked Python object
"""

# ===== IMPORTS =====
from pydantic_settings import BaseSettings
from typing import Optional

# ===== SETTINGS CLASS =====
# Pydantic automatically:
# ✓ Reads .env file
# ✓ Validates types
# ✓ Provides default values
# ✓ Raises errors if required fields missing

class Settings(BaseSettings):
    """
    Application settings loaded from .env file
    
    USAGE IN CODE:
    ----
    from app.config import settings
    
    # Access like attributes
    print(settings.GEMINI_API_KEY)
    print(settings.DEBUG)
    print(settings.DATABASE_URL)
    
    VALIDATION:
    ----
    If GEMINI_API_KEY is not in .env → Error on startup (fail fast!)
    If DEBUG is "hello" instead of true/false → Error
    
    TYPE CHECKING:
    ----
    ENVIRONMENT: str  # Must be string
    DEBUG: bool       # Must be boolean
    MAX_UPLOAD_SIZE: int  # Must be integer
    """
    
    # ===== REQUIRED FIELDS =====
    # No default value = required in .env
    # Missing = Error on startup
    
    # API Keys
    GEMINI_API_KEY: str
    PINECONE_API_KEY: str
    PINECONE_ENVIRONMENT: str
    PINECONE_INDEX_NAME: str
    
    # Database
    DATABASE_URL: Optional[str] = None
    
    # ===== OPTIONAL FIELDS WITH DEFAULTS =====
    # Have default value = not required
    # Can be overridden in .env
    
    # Application
    ENVIRONMENT: str = "development"  # development, staging, production
    DEBUG: bool = False
    APP_VERSION: str = "0.1.0"
    
    # Security
    SECRET_KEY: str = "dev-secret-key-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # CORS
    ALLOWED_ORIGINS: list = ["http://localhost:3000", "http://localhost:8000"]
    
    # File Upload
    MAX_UPLOAD_SIZE: int = 52428800  # 50MB
    UPLOAD_DIR: str = "./uploads"
    ALLOWED_FILE_TYPES: list = ["pdf"]
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    # PDF Processing
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    
    # ===== INTERNAL CONFIGURATION =====
    class Config:
        """Tell Pydantic how to load settings"""
        
        # Read from .env file
        env_file = ".env"
        
        # Case sensitive: DATABASE_URL ≠ database_url
        # Production: Should be case-sensitive!
        case_sensitive = True


# ===== CREATE SETTINGS INSTANCE =====
# This is created when app starts
# Raises error if .env missing or invalid
try:
    settings = Settings()
except Exception as e:
    print(f"❌ Failed to load settings: {e}")
    print("Make sure .env file exists with required variables!")
    raise


# ===== EXAMPLE USAGE =====
# In other files:
# ----
# from app.config import settings
# 
# @app.get("/status")
# async def status():
#     return {
#         "environment": settings.ENVIRONMENT,
#         "debug": settings.DEBUG,
#         "version": settings.APP_VERSION
#     }
#
# In rag initialization (main.py):
# ----
# rag = init_rag(
#     gemini_api_key=settings.GEMINI_API_KEY,
#     pinecone_api_key=settings.PINECONE_API_KEY,
#     pinecone_environment=settings.PINECONE_ENVIRONMENT,
#     pinecone_index_name=settings.PINECONE_INDEX_NAME
# )
