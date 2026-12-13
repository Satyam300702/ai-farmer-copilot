
import os
import uuid
from datetime import datetime

import requests
import streamlit as st


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Farmer Copilot",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    configured_url = st.secrets.get("API_BASE_URL", "")
except Exception:
    configured_url = ""

API_BASE_URL = (
    configured_url
    or os.getenv("API_BASE_URL")
    or "http://127.0.0.1:8000"
).rstrip("/")


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------
def current_time():
    return datetime.now().isoformat()


def format_date(timestamp):
    try:
        dt = datetime.fromisoformat(timestamp)
        return dt.strftime("%d %b %Y, %I:%M %p")
    except (ValueError, TypeError):
        return "Previous conversation"


def get_chat_title(messages):
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content", "").strip()
            if content:
                return content[:34] + ("..." if len(content) > 34 else "")
    return "Saved conversation"


def fetch_chat_threads():
    """Retrieve saved thread IDs from PostgreSQL through FastAPI."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/chat/threads",
            timeout=30,
        )
        response.raise_for_status()

        payload = response.json()
        return payload.get("threads", [])

    except requests.RequestException as exc:
        st.session_state.history_error = str(exc)
        return None


def fetch_chat_history(chat_id):
    """Retrieve conversation messages for a thread."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/chat/history/{chat_id}",
            timeout=30,
        )
        response.raise_for_status()

        payload = response.json()

        messages = [
            {
                "role": item.get("role", "assistant"),
                "content": item.get("content", ""),
                "image_bytes": None,
                "image_name": None,
                "metadata": None,
            }
            for item in payload.get("messages", [])
        ]

        return messages

    except requests.RequestException as exc:
        st.session_state.history_error = str(exc)
        return None


def load_saved_chats():
    """Load saved PostgreSQL conversations into Streamlit session state."""

    threads = fetch_chat_threads()

    if threads is None:
        return

    for thread in threads:
        chat_id = thread["thread_id"]
        last_updated = thread.get("last_updated") or current_time()

        if chat_id not in st.session_state.chats:
            st.session_state.chats[chat_id] = {
                "title": f"Chat · {format_date(last_updated)}",
                "created_at": format_date(last_updated),
                "sort_key": last_updated,
                "messages": [],
                "history_loaded": False,
            }

    st.session_state.chats_loaded = True


def create_new_chat():
    chat_id = str(uuid.uuid4())

    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "created_at": format_date(current_time()),
        "sort_key": current_time(),
        "messages": [],
        "history_loaded": True,
    }

    st.session_state.active_chat_id = chat_id


def open_chat(chat_id):
    """Select a conversation and load its messages when needed."""

    st.session_state.active_chat_id = chat_id

    chat = st.session_state.chats[chat_id]

    if not chat["history_loaded"]:
        messages = fetch_chat_history(chat_id)

        if messages is not None:
            chat["messages"] = messages
            chat["history_loaded"] = True
            chat["title"] = get_chat_title(messages)


def call_farmer_copilot(chat_id, message, image_file):
    """Send a message and optional image to FastAPI."""

    form_data = {
        "message": message,
        "thread_id": chat_id,
    }

    files = None

    if image_file is not None:
        files = {
            "image": (
                image_file.name,
                image_file.getvalue(),
                image_file.type or "application/octet-stream",
            )
        }

    response = requests.post(
        f"{API_BASE_URL}/chat",
        data=form_data,
        files=files,
        timeout=300,
    )

    response.raise_for_status()
    return response.json()


# ---------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------
if "chats" not in st.session_state:
    st.session_state.chats = {}

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None

if "chats_loaded" not in st.session_state:
    st.session_state.chats_loaded = False

if "history_error" not in st.session_state:
    st.session_state.history_error = None


# Load saved conversations once per Streamlit session.
if not st.session_state.chats_loaded:
    load_saved_chats()

# If no saved chats exist, create a new conversation.
if not st.session_state.chats:
    create_new_chat()

# Automatically select the most recent saved conversation.
if st.session_state.active_chat_id is None:
    latest_chat = max(
        st.session_state.chats.items(),
        key=lambda item: item[1].get("sort_key", ""),
    )
    st.session_state.active_chat_id = latest_chat[0]


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:

    st.title("🌱 AI Farmer Copilot")
    st.caption("Your agricultural AI assistant")

    if st.button(
        "＋ New Chat",
        type="primary",
        use_container_width=True,
    ):
        create_new_chat()
        st.rerun()

    st.divider()
    st.subheader("💬 Chat History")

    sorted_chats = sorted(
        st.session_state.chats.items(),
        key=lambda item: item[1].get("sort_key", ""),
        reverse=True,
    )

    if not sorted_chats:
        st.caption("No conversations yet.")

    for chat_id, chat in sorted_chats:

        selected = chat_id == st.session_state.active_chat_id

        label = ("● " if selected else "") + chat["title"]

        if st.button(
            label,
            key=f"select_chat_{chat_id}",
            use_container_width=True,
        ):
            open_chat(chat_id)
            st.rerun()

    st.divider()

    st.caption("Saved conversations")
    st.caption(f"Total chats: {len(st.session_state.chats)}")

    st.caption("Backend URL")
    st.code(API_BASE_URL)


# ---------------------------------------------------------
# Main chat page
# ---------------------------------------------------------
active_chat_id = st.session_state.active_chat_id
active_chat = st.session_state.chats[active_chat_id]

# Lazy-load history for the active saved conversation.
if not active_chat["history_loaded"]:
    open_chat(active_chat_id)

st.title("🌾 AI Farmer Copilot")

st.caption(
    "Ask farming questions, identify crop diseases, "
    "and get weather-related guidance."
)

if st.session_state.history_error:
    st.warning(
        "Some chat history could not be loaded. "
        "Please check whether the FastAPI backend is running."
    )

# Empty conversation welcome screen.
if not active_chat["messages"]:

    st.info(
        "Namaste! 👋 Main AI Farmer Copilot hoon. "
        "Aap crop, disease, irrigation, fertilizer ya weather ke "
        "baare mein sawaal pooch sakte hain."
    )

    st.write("**Example questions:**")
    st.write("• गेहूँ की फसल में पीली पत्तियों का क्या कारण हो सकता है?")
    st.write("• What causes brown spots on tomato leaves?")
    st.write("• Kal Meerut mein baarish hogi?")


# ---------------------------------------------------------
# Display conversation messages
# ---------------------------------------------------------
for message in active_chat["messages"]:

    with st.chat_message(message["role"]):

        if message.get("content"):
            st.markdown(message["content"])

        if message.get("image_bytes"):
            st.image(
                message["image_bytes"],
                caption=message.get("image_name") or "Uploaded plant image",
                width=280,
            )

        metadata = message.get("metadata")

        if metadata and message["role"] == "assistant":

            available_metadata = {
                key: value
                for key, value in metadata.items()
                if value
            }

            if available_metadata:
                with st.expander("Detected information"):
                    for key, value in available_metadata.items():
                        st.write(
                            f"**{key.replace('_', ' ').title()}:** {value}"
                        )


# ---------------------------------------------------------
# Image upload
# ---------------------------------------------------------
uploaded_image = st.file_uploader(
    "Upload plant image (optional)",
    type=["jpg", "jpeg", "png"],
    key=f"plant_image_{active_chat_id}_{len(active_chat['messages'])}",
    help="JPG/PNG only. Maximum size: 5 MB.",
)


# ---------------------------------------------------------
# Chat input
# ---------------------------------------------------------
prompt = st.chat_input("Apni farming query yahan likhein...")


# ---------------------------------------------------------
# Process user message
# ---------------------------------------------------------
if prompt or uploaded_image is not None:

    user_text = (prompt or "").strip()

    if uploaded_image is not None and uploaded_image.size > 5 * 1024 * 1024:

        st.error("Image size 5 MB se kam honi chahiye.")

    else:

        if uploaded_image is not None and not user_text:
            user_text = "Please identify the plant disease in this image."

        if not user_text:

            st.warning("Apna sawaal type karein ya plant image upload karein.")

        else:

            user_message = {
                "role": "user",
                "content": user_text,
                "image_bytes": (
                    uploaded_image.getvalue()
                    if uploaded_image is not None
                    else None
                ),
                "image_name": (
                    uploaded_image.name
                    if uploaded_image is not None
                    else None
                ),
                "metadata": None,
            }

            active_chat["messages"].append(user_message)

            if active_chat["title"] == "New chat":
                active_chat["title"] = get_chat_title(
                    [user_message]
                )

            active_chat["sort_key"] = current_time()

            with st.chat_message("user"):

                st.markdown(user_text)

                if uploaded_image is not None:
                    st.image(uploaded_image, width=280)

            with st.chat_message("assistant"):

                with st.spinner("Your copilot is thinking... 🌱"):

                    try:

                        result = call_farmer_copilot(
                            active_chat_id,
                            user_text,
                            uploaded_image,
                        )

                        answer = (
                            result.get("answer")
                            or "Mujhe answer nahi mila."
                        )

                        st.markdown(answer)

                        metadata = {
                            "intent": result.get("intent"),
                            "crop": result.get("crop"),
                            "disease": result.get("disease"),
                            "category": result.get("category"),
                            "topic": result.get("topic"),
                            "location": result.get("location"),
                        }

                        active_chat["messages"].append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "image_bytes": None,
                                "image_name": None,
                                "metadata": metadata,
                            }
                        )

                        if any(metadata.values()):

                            with st.expander("Detected information"):

                                for key, value in metadata.items():
                                    if value:
                                        st.write(
                                            f"**{key.replace('_', ' ').title()}:** "
                                            f"{value}"
                                        )

                    except requests.RequestException as exc:

                        error_message = (
                            "Backend se connection nahi ho paaya. "
                            "FastAPI server aur API_BASE_URL check karein.\n\n"
                            f"Details: {exc}"
                        )

                        st.error(error_message)

                        active_chat["messages"].append(
                            {
                                "role": "assistant",
                                "content": error_message,
                                "image_bytes": None,
                                "image_name": None,
                                "metadata": None,
                            }
                        )

                    except Exception as exc:

                        error_message = f"Unexpected error: {exc}"

                        st.error(error_message)

                        active_chat["messages"].append(
                            {
                                "role": "assistant",
                                "content": error_message,
                                "image_bytes": None,
                                "image_name": None,
                                "metadata": None,
                            }
                        )

            st.rerun()
