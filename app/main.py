from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.storage import init_db
from app.routers import chatbot, dashboard, nlp, vision
from app.services.pipeline import pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Smart Retail & Customer Intelligence Platform",
    description=(
        "AI-powered retail platform: returning-customer face recognition, "
        "product image classification, review/chat sentiment analysis, and "
        "a hybrid FAQ chatbot — all behind one production-style API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(vision.router)
app.include_router(nlp.router)
app.include_router(chatbot.router)
app.include_router(dashboard.router)


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "Smart Retail & Customer Intelligence Platform",
        "status": "running",
        "models_ready": pipeline.ready(),
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "models_ready": pipeline.ready()}
