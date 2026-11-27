import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from chatbot_api.backend import ChatState, create_chatbot

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.chatbot = await create_chatbot()
    yield


app = FastAPI(lifespan=lifespan)

default_origins = (
    "https://faculty-availability-tracker-for-st.vercel.app,"
    "http://localhost:5173,http://127.0.0.1:5173"
)
allowed_origins = [
    origin.strip()
    for origin in os.getenv("CHAT_ALLOWED_ORIGINS", default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
async def read_root() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(chat_request: ChatRequest, request: Request) -> ChatResponse:
    if chat_request.messages[-1].role != "user":
        raise HTTPException(
            status_code=422,
            detail="The last message must be from the user.",
        )

    messages: list[BaseMessage] = [
        HumanMessage(content=message.content)
        if message.role == "user"
        else AIMessage(content=message.content)
        for message in chat_request.messages
    ]
    graph_input: ChatState = {"messages": messages}

    try:
        response = await request.app.state.chatbot.ainvoke(graph_input)
    except Exception as exc:
        logger.exception("Chatbot request failed")
        raise HTTPException(
            status_code=502,
            detail="The chatbot is temporarily unavailable.",
        ) from exc

    reply = response["messages"][-1].content
    if not isinstance(reply, str):
        raise HTTPException(
            status_code=502,
            detail="The chatbot returned an unsupported response format.",
        )

    return ChatResponse(reply=reply)