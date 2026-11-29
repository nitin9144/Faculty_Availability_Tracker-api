import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from urllib.error import HTTPError, URLError
from urllib.request import Request as URLRequest, urlopen
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from chatbot_api.backend import create_chatbot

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
SUPABASE_REST_URL = (
    f"https://{os.environ['SUPABASE_PROJECT_REF']}.supabase.co/rest/v1/chat_sessions"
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
    allow_headers=["Content-Type", "Authorization", "apikey"],
)


class ChatRequest(BaseModel):
    session_id: UUID
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
async def read_root() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(chat_request: ChatRequest, request: Request) -> ChatResponse:
    config = {"configurable": {"thread_id": str(chat_request.session_id)}}
    authorization = request.headers.get("authorization", "")
    scheme, separator, access_token = authorization.partition(" ")
    api_key = request.headers.get("apikey")
    if scheme.lower() != "bearer" or not separator or not access_token or not api_key:
        raise HTTPException(status_code=401, detail="A valid student session is required.")

    def load_owned_session_messages() -> list[dict[str, str]] | None:
        request_url = (
            f"{SUPABASE_REST_URL}?id=eq.{chat_request.session_id}"
            "&select=id,chat_messages(role,content)&chat_messages.order=id.asc"
        )
        supabase_request = URLRequest(
            request_url,
            headers={
                "apikey": api_key,
                "Authorization": f"Bearer {access_token}",
            },
        )
        with urlopen(supabase_request, timeout=10) as response:
            rows = json.loads(response.read())
        if not any(row.get("id") == str(chat_request.session_id) for row in rows):
            return None
        session = next(row for row in rows if row.get("id") == str(chat_request.session_id))
        return session.get("chat_messages") or []

    try:
        try:
            session_messages = await asyncio.to_thread(load_owned_session_messages)
        except HTTPError as exc:
            if exc.code in (401, 403):
                raise HTTPException(
                    status_code=401,
                    detail="A valid student session is required.",
                ) from exc
            logger.exception("Could not verify chatbot session ownership")
            raise HTTPException(
                status_code=502,
                detail="The chatbot is temporarily unavailable.",
            ) from exc
        except (URLError, TimeoutError, json.JSONDecodeError):
            logger.exception("Could not verify chatbot session ownership")
            raise HTTPException(
                status_code=502,
                detail="The chatbot is temporarily unavailable.",
            )

        if session_messages is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")

        chatbot = request.app.state.chatbot
        saved_state = await chatbot.aget_state(config)
        saved_messages = saved_state.values.get("messages", [])
        if saved_messages:
            graph_messages = [HumanMessage(content=chat_request.message)]
        else:
            graph_messages = [
                HumanMessage(content=message["content"])
                if message["role"] == "user"
                else AIMessage(content=message["content"])
                for message in session_messages
            ]
            if (
                not session_messages
                or session_messages[-1].get("role") != "user"
                or session_messages[-1].get("content") != chat_request.message
            ):
                graph_messages.append(HumanMessage(content=chat_request.message))

        response = await chatbot.ainvoke({"messages": graph_messages}, config=config)
    except HTTPException:
        raise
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