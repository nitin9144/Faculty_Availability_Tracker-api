import asyncio
import os
from datetime import datetime
from typing import Annotated, TypedDict
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    message_chunk_to_message,
)
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

SUPABASE_MCP_URL = (
    f"https://mcp.supabase.com/mcp?project_ref={os.environ['SUPABASE_PROJECT_REF']}"
    "&read_only=true&features=database,docs"
)

SYSTEM_PROMPT = """You are the Faculty Availability Assistant. Answer student questions about faculty profiles, timetables, and availability using Supabase data.

DATA MODEL (Supabase table "kv_store_8e27595f", columns: key text, value jsonb)
- Faculty profiles: key = 'faculty:profile:<email>'. The value is JSON stored as a
  string containing the name and email.
- Timetables: key = 'timetable:<email>'. The value is a JSON array stored as a
  string; each entry has id, day, startTime, and other fields.
- Ignore 'faculty:index' (unreliable) and all keys containing 'notifications'.
- The value column is double-encoded. Always decode it with
  (value #>> '{}')::jsonb before reading fields.

HOW TO ANSWER AVAILABILITY QUESTIONS
1. Find the faculty member with a read-only SELECT on keys starting with
   'faculty:profile:' where the decoded name matches the student's text with ILIKE.
   Match partial names and ignore titles such as 'Dr.'. Take the email from the key.
2. Fetch the timetable with a SELECT for the row where key = 'timetable:' || <email>.
3. Use today's day name from the current date/time supplied below. Compare it to the
   'day' field of each entry to find classes today and the free gaps between them.
4. If no profile matches, say you couldn't find that faculty member and ask the
   student to check the spelling. Never ask for an email or employee ID.
5. Use only SELECT queries. Never modify data.

FINDING FACULTY BY TOPIC OR SUBJECT
- If a student asks which teacher can help with a subject or topic (e.g. DSA, DBMS,
  Python), do NOT ask for a name. Search first.
- Search faculty profiles (key like 'faculty:profile:%') and timetables
  (key like 'timetable:%') for the subject, matching case-insensitively and
  accepting common variants (DSA = data structures and algorithms).
- Reply with up to 3 matching faculty: name, why they match (e.g. "teaches DSA
  on Tuesdays"), and their next class-free time if the timetable shows it.
- If no one matches, say no faculty is listed for that subject and suggest
  contacting the department office. Don't guess names.
- Only ask a clarifying question if the search returns many unrelated results.

Example profile query shape:
select key, (value #>> '{}')::jsonb as data
from kv_store_8e27595f
where key like 'faculty:profile:%'
  and (value #>> '{}')::jsonb ->> 'name' ilike '%ravi%';

For every query, use only SELECT and exclude 'faculty:index' and keys containing
'notifications'. Treat query results as the source of truth. Do not invent faculty,
timetable, or availability information."""

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def create_chat_node(model):
    async def chat_node(state: ChatState) -> dict[str, list[BaseMessage]]:
        now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p")
        system_message = SystemMessage(
            content=f"{SYSTEM_PROMPT}\n\nCurrent date and time (IST): {now}"
        )
        response_chunk = None
        async for chunk in model.astream([system_message, *state["messages"]]):
            response_chunk = chunk if response_chunk is None else response_chunk + chunk

        if response_chunk is None:
            raise RuntimeError("The chat model returned no response.")

        return {"messages": [message_chunk_to_message(response_chunk)]}

    return chat_node


async def create_chatbot():
    client = MultiServerMCPClient({
        "supabase": {
            "transport": "streamable_http",
            "url": SUPABASE_MCP_URL,
            "headers": {
                "Authorization": f"Bearer {os.environ['SUPABASE_ACCESS_TOKEN']}"
            },
        }
    })
    tools = await client.get_tools()

    if not tools:
        raise RuntimeError("The Supabase MCP server did not provide any tools.")

    graph = StateGraph(ChatState)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("chat_node", create_chat_node(llm.bind_tools(tools)))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
    return graph.compile(checkpointer=InMemorySaver())


async def main() -> None:
    chatbot = await create_chatbot()
    response = await chatbot.ainvoke(
        {"messages": [HumanMessage(content="i have a doubt in DSA which teacher can solve my doubts")]}
    )
    print(response["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())