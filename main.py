from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from typing import Optional
import uuid

from app.routes.voice import router as voice_router, set_chat_service
from app.routes.portfolio import router as portfolio_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.services.chat_service import ChatService

    chat_service = ChatService()
    app.state.chat_service = chat_service
    set_chat_service(chat_service)
    try:
        yield
    finally:
        set_chat_service(None)
        app.state.chat_service = None


app = FastAPI(title="WOW Agent", lifespan=lifespan)

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(voice_router)
app.include_router(portfolio_router)


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


@app.post("/chat")
def chat_endpoint(chat_request: ChatRequest, request: Request):
    chat_service = getattr(request.app.state, "chat_service", None)
    if chat_service is None:
        raise HTTPException(status_code=503, detail="Chat service is starting")

    session_id = chat_request.session_id or str(uuid.uuid4())
    return chat_service.ask(query=chat_request.message, session_id=session_id)


@app.get("/")
def root():
    return {"status": "WOW Agent running"}
