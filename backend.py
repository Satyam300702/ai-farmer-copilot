
import os
import uuid
import traceback
from typing import Annotated

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from langchain_core.messages import HumanMessage, AIMessage

from agent.graph import graph, pool


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="AI Farmer Copilot",
    description="AI Farmer Copilot backend"
)


# =========================================================
# CORS CONFIGURATION
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
        "null",
        "https://ai-farmer-copilot-b3slx749gd9vyosw6zgexm.streamlit.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# IMAGE CONFIGURATION
# =========================================================

MAX_IMAGE_SIZE = 5 * 1024 * 1024

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/jpg"
}


# =========================================================
# ROOT ENDPOINT
# =========================================================

@app.get("/")
def root():
    return {
        "message": "AI Farmer Copilot backend is running"
    }


# =========================================================
# CHAT ENDPOINT
# =========================================================

@app.post("/chat")
async def chat(
    message: Annotated[str | None, Form()] = None,
    thread_id: Annotated[str | None, Form()] = None,
    image: Annotated[UploadFile | None, File()] = None
):

    print("Message:", message)
    print("Thread ID:", thread_id)

    if not thread_id:
        thread_id = str(uuid.uuid4())

    image_path = None

    try:

        # -------------------------------------------------
        # IMAGE VALIDATION
        # -------------------------------------------------

        if image:

            if image.content_type not in ALLOWED_IMAGE_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail="Only JPG, JPEG and PNG images are allowed"
                )

            data = await image.read()

            if len(data) > MAX_IMAGE_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail="Image size must be less than 5 MB"
                )

            os.makedirs("uploads", exist_ok=True)

            extension = os.path.splitext(
                image.filename or ""
            )[1].lower()

            if extension not in {".jpg", ".jpeg", ".png"}:
                extension = (
                    ".png"
                    if image.content_type == "image/png"
                    else ".jpg"
                )

            image_path = os.path.join(
                "uploads",
                f"{uuid.uuid4()}{extension}"
            )

            with open(image_path, "wb") as file:
                file.write(data)

            print("IMAGE SAVED:", image_path)

        # -------------------------------------------------
        # LANGGRAPH EXECUTION
        # -------------------------------------------------

        result = graph.invoke(
            {
                "user_input": message,
                "image_path": image_path,
                "messages": [
                    HumanMessage(content=message or "")
                ]
            },
            config={
                "configurable": {
                    "thread_id": thread_id
                }
            }
        )

        answer = result.get(
            "answer",
            "Mujhe answer nahi mila"
        )

        return JSONResponse(
            content={
                "thread_id": thread_id,
                "answer": answer,
                "intent": result.get("intent"),
                "crop": result.get("crop"),
                "disease": result.get("disease"),
                "category": result.get("category"),
                "topic": result.get("topic"),
                "location": result.get("location"),
                "required_tools": result.get(
                    "required_tools",
                    []
                )
            }
        )

    except HTTPException:
        raise

    except Exception as exc:

        print("\nERROR IN CHAT ENDPOINT")
        print(type(exc).__name__, str(exc))

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)}"
        )

    finally:
        print("Chat request completed")


# =========================================================
# GET ALL SAVED USER CONVERSATIONS
# =========================================================

@app.get("/chat/threads")
def get_chat_threads():

    try:

        # Get a healthy connection from the pool
        with pool.connection() as conn:

            with conn.cursor() as cur:

                cur.execute("""
                    SELECT
                        thread_id,
                        MAX(checkpoint->>'ts') AS last_updated,
                        COUNT(*) AS checkpoint_count

                    FROM checkpoints

                    WHERE thread_id ~*
                    '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'

                    GROUP BY thread_id

                    ORDER BY MAX(checkpoint->>'ts') DESC
                """)

                rows = cur.fetchall()

        threads = []

        for row in rows:

            threads.append({
                "thread_id": row["thread_id"],
                "last_updated": row["last_updated"],
                "checkpoint_count": row["checkpoint_count"]
            })

        return {
            "total": len(threads),
            "threads": threads
        }

    except Exception as exc:

        print("ERROR LOADING CHAT THREADS")
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not load saved conversations: {str(exc)}"
        )


# =========================================================
# GET SPECIFIC CHAT HISTORY
# =========================================================

@app.get("/chat/history/{thread_id}")
def get_chat_history(thread_id: str):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        state = graph.get_state(config)

        if not state or not state.values:

            return {
                "thread_id": thread_id,
                "messages": []
            }

        history = []

        for msg in state.values.get("messages", []):

            if isinstance(msg, HumanMessage):
                role = "user"

            elif isinstance(msg, AIMessage):
                role = "assistant"

            else:
                continue

            content = msg.content

            if isinstance(content, str):

                text_content = content

            elif isinstance(content, list):

                text_parts = [
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                ]

                text_content = "\n".join(text_parts)

            else:
                text_content = str(content)

            history.append({
                "role": role,
                "content": text_content
            })

        return {
            "thread_id": thread_id,
            "messages": history
        }

    except Exception as exc:

        print("ERROR LOADING CHAT HISTORY")
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not load chat history: {str(exc)}"
        )
