"""Muse FastAPI application. Run: uvicorn app.main:app --reload"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import analysis, health, models, similarity, songs, upload
from app.database.database import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Muse", version="0.1", lifespan=lifespan,
              description="Research prototype: emotional trajectory analysis of music. Higher-order emotions are "
                          "prototype interpretations, not supervised predictions.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
for r in (upload.router, analysis.router, songs.router, similarity.router, models.router, health.router):
    app.include_router(r)
