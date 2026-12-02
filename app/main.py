"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI

from app.api.routes import router

load_dotenv()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Smart Server Health Diagnostics API",
        version="1.0.0",
        description="Live system metrics, deterministic health status and LLM-generated diagnostics.",
    )
    application.include_router(router)
    return application


app = create_app()
