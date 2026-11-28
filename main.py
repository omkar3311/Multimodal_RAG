import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from utility import (
    clear_vector_store,
    create_vector_store,
    generate_answer,
    get_session_collection_name,
    rerank_chunks,
    retrieve_chunks,
)

load_dotenv()

app = FastAPI(title="Multimodal RAG Agent")

templates = Jinja2Templates(directory="templates")

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)

UPLOAD_DIR = "uploads"
DB_DIR = "chroma_db"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
)

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

SESSIONS: Dict[str, dict] = {}

VECTOR_DB = Chroma(
    collection_name="sess_default",
    embedding_function=embedding_model,
    persist_directory=DB_DIR,
)
clear_vector_store(VECTOR_DB)

FILE_NAMES = []
PDF_NAME = None
CHAT_HISTORY = []

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".csv",
    ".txt",
    ".md",
    ".text",
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".flac",
    ".aac",
    ".wma",
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".flv",
    ".wmv",
}


def get_or_create_session(session_id: Optional[str] = None) -> dict:
    """Returns or initializes isolated session state containing its vector store, filenames, and history.

    Args:
        session_id: Identifier of the chat session.

    Returns:
        Dictionary with session metadata and dedicated Chroma vector store.
    """
    global SESSIONS, VECTOR_DB, PDF_NAME, FILE_NAMES, CHAT_HISTORY

    sid = session_id if (session_id and str(session_id).strip()) else "default"
    if sid not in SESSIONS:
        coll_name = get_session_collection_name(sid)
        db = Chroma(
            collection_name=coll_name,
            embedding_function=embedding_model,
            persist_directory=DB_DIR,
        )
        SESSIONS[sid] = {
            "filenames": [],
            "pdf_name": None,
            "history": [],
            "vector_db": db,
        }

    session_data = SESSIONS[sid]
    VECTOR_DB = session_data["vector_db"]
    PDF_NAME = session_data["pdf_name"]
    FILE_NAMES = session_data["filenames"]
    CHAT_HISTORY = session_data["history"]

    return session_data


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Renders the web application homepage.

    Args:
        request: The incoming FastAPI HTTP request.

    Returns:
        HTMLResponse rendering the index.html template.
    """
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/upload")
async def upload_pdf(
    pdf: List[UploadFile] = File(default=None),
    files: List[UploadFile] = File(default=None),
    session_id: Optional[str] = Form(default=None),
):
    """Accepts single or multiple file uploads across modalities, indexes them into a session-isolated Chroma collection, and resets history.

    Erases prior documents from the session Chroma collection without deleting the underlying storage directory.

    Args:
        pdf: List of uploaded files under the 'pdf' form field.
        files: List of uploaded files under the 'files' form field.
        session_id: Optional session identifier for isolated vector storage.

    Returns:
        JSON response indicating upload success and indexed filenames.
    """
    session_data = get_or_create_session(session_id)
    sid = session_id if (session_id and str(session_id).strip()) else "default"

    incoming_files = [f for f in (files or []) + (pdf or []) if f.filename]

    if not incoming_files:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "message": "Please upload at least one valid file.",
            },
        )

    for uploaded_file in incoming_files:
        ext = Path(uploaded_file.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": f"Unsupported file type: {uploaded_file.filename}. Supported types: PDF, CSV, TXT, Audio, Video.",
                },
            )

    session_upload_dir = Path(UPLOAD_DIR) / sid
    shutil.rmtree(session_upload_dir, ignore_errors=True)
    os.makedirs(session_upload_dir, exist_ok=True)

    saved_paths = []
    saved_names = []

    for uploaded_file in incoming_files:
        dest_path = session_upload_dir / uploaded_file.filename
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(uploaded_file.file, buffer)
        saved_paths.append(str(dest_path))
        saved_names.append(uploaded_file.filename)

    coll_name = get_session_collection_name(sid)
    session_data["vector_db"] = create_vector_store(
        file_paths=saved_paths,
        embedding_model=embedding_model,
        persist_directory=DB_DIR,
        vector_store=session_data["vector_db"],
        collection_name=coll_name,
    )

    session_data["filenames"] = saved_names
    if len(saved_names) == 1:
        session_data["pdf_name"] = saved_names[0]
    elif len(saved_names) <= 3:
        session_data["pdf_name"] = ", ".join(saved_names)
    else:
        session_data["pdf_name"] = f"{len(saved_names)} files ({', '.join(saved_names[:2])}...)"

    session_data["history"] = []

    get_or_create_session(sid)

    return {
        "success": True,
        "filename": session_data["pdf_name"],
        "filenames": session_data["filenames"],
        "session_id": sid,
    }


@app.post("/chat")
async def chat(
    query: str = Form(...),
    session_id: Optional[str] = Form(default=None),
):
    """Processes questions using session-isolated multimodal RAG retrieval, CrossEncoder reranking, and LLM generation.

    Args:
        query: User input query received from the chat form.
        session_id: Optional session identifier for querying session-specific documents.

    Returns:
        JSON response with the generated answer, conversation history, and retrieval diagnostics.
    """
    session_data = get_or_create_session(session_id)
    sid = session_id if (session_id and str(session_id).strip()) else "default"

    if session_data["vector_db"] is None or not session_data["filenames"]:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "message": "Please upload documents for this chat first.",
            },
        )

    retrieved_docs = retrieve_chunks(
        query=query,
        vector_store=session_data["vector_db"],
        k=10,
    )

    reranked_docs = rerank_chunks(
        query=query,
        docs=retrieved_docs,
        top_k=3,
    )

    answer = generate_answer(
        llm=llm,
        query=query,
        docs=reranked_docs,
    )

    session_data["history"].append(
        {
            "role": "user",
            "content": query,
        }
    )

    session_data["history"].append(
        {
            "role": "assistant",
            "content": answer,
        }
    )

    retrieved = []
    for doc in retrieved_docs:
        retrieved.append(
            {
                "content": doc.page_content,
                "score": doc.metadata.get("similarity_score", 0.0),
            }
        )

    reranked = []
    for doc in reranked_docs:
        reranked.append(
            {
                "content": doc.page_content,
                "score": doc.metadata.get("rerank_score", 0.0),
            }
        )

    get_or_create_session(sid)

    return {
        "success": True,
        "answer": answer,
        "history": session_data["history"],
        "retrieved_chunks": retrieved,
        "reranked_chunks": reranked,
        "filename": session_data["pdf_name"],
        "session_id": sid,
    }


@app.get("/history")
async def history(session_id: Optional[str] = None):
    """Retrieves session chat conversation history and active filenames.

    Args:
        session_id: Optional session identifier.

    Returns:
        JSON object containing chat history list and active filename string.
    """
    session_data = get_or_create_session(session_id)
    return {
        "history": session_data["history"],
        "filename": session_data["pdf_name"],
        "filenames": session_data["filenames"],
        "session_id": session_id or "default",
    }


@app.post("/clear")
async def clear_chat(session_id: Optional[str] = Form(default=None)):
    """Resets the chat conversation history for a specific session.

    Args:
        session_id: Optional session identifier.

    Returns:
        JSON object confirming the chat history has been cleared.
    """
    session_data = get_or_create_session(session_id)
    session_data["history"] = []
    return {
        "success": True,
        "session_id": session_id or "default",
    }