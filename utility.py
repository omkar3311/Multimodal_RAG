import os
import subprocess
from pathlib import Path
from typing import List, Optional, Union

from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

reranker = None


def _get_reranker():
    """Load the CrossEncoder only when reranking is actually requested."""
    global reranker
    if reranker is None:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return reranker


def extract_audio_from_video(video_path: str, output_audio_path: str) -> str:
    """Extracts an audio track from a video file using ffmpeg.

    Args:
        video_path: Path to the input video file.
        output_audio_path: Destination path for the extracted audio file.

    Returns:
        The path to the extracted audio file.

    Raises:
        RuntimeError: If ffmpeg execution fails.
    """
    command = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "libmp3lame",
        "-ar",
        "16000",
        "-ac",
        "1",
        output_audio_path,
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        error_msg = result.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"FFmpeg audio extraction failed: {error_msg}")
    return output_audio_path


def transcribe_audio_whisper(audio_path: str) -> str:
    """Transcribes an audio file into text using OpenAI Whisper.

    This function attempts transcription using the official OpenAI Whisper API
    if OPENAI_API_KEY is configured, falls back to a locally installed whisper package,
    or uses the Groq Whisper transcription API with GROQ_API_KEY.

    Args:
        audio_path: Path to the audio file on disk.

    Returns:
        The transcribed text content as a string.

    Raises:
        RuntimeError: If transcription fails across all available Whisper engines.
    """
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=openai_api_key)
            with open(audio_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                )
            return transcription.text
        except Exception:
            pass

    try:
        import whisper

        model = whisper.load_model("base")
        result = model.transcribe(audio_path)
        return result.get("text", "")
    except Exception:
        pass

    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        try:
            from groq import Groq

            groq_client = Groq(api_key=groq_api_key)
            with open(audio_path, "rb") as audio_file:
                transcription = groq_client.audio.transcriptions.create(
                    model="whisper-large-v3",
                    file=audio_file,
                )
            return transcription.text
        except Exception as exc:
            raise RuntimeError(f"Whisper transcription failed via Groq: {exc}") from exc

    raise RuntimeError("Whisper transcription failed: No valid OpenAI, local Whisper, or Groq API key available.")


def load_document_by_type(file_path: str) -> List[Document]:
    """Loads and converts a single file into LangChain Document instances based on its extension.

    Supported modalities:
    - PDF: Extracted via PyPDFLoader.
    - CSV: Extracted via CSVLoader (per row).
    - Text: Extracted via TextLoader (.txt, .md, .text).
    - Audio: Transcribed to text via OpenAI Whisper.
    - Video: Audio extracted and transcribed via OpenAI Whisper.

    Args:
        file_path: Filesystem path of the file to load.

    Returns:
        A list of LangChain Document objects with media_type and filename metadata.

    Raises:
        ValueError: If the file extension is not among the supported modalities.
    """
    ext = Path(file_path).suffix.lower()
    filename = os.path.basename(file_path)

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["media_type"] = "pdf"
            doc.metadata["filename"] = filename
        return docs

    if ext == ".csv":
        try:
            loader = CSVLoader(file_path=file_path, encoding="utf-8")
            docs = loader.load()
        except Exception:
            loader = CSVLoader(file_path=file_path, autodetect_encoding=True)
            docs = loader.load()
        for doc in docs:
            doc.metadata["media_type"] = "csv"
            doc.metadata["filename"] = filename
        return docs

    if ext in [".txt", ".md", ".text"]:
        try:
            loader = TextLoader(file_path=file_path, encoding="utf-8")
            docs = loader.load()
        except Exception:
            loader = TextLoader(file_path=file_path, autodetect_encoding=True)
            docs = loader.load()
        for doc in docs:
            doc.metadata["media_type"] = "text"
            doc.metadata["filename"] = filename
        return docs

    if ext in [".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma"]:
        transcript = transcribe_audio_whisper(file_path)
        if not transcript or not transcript.strip():
            transcript = f"[No audible speech detected in audio file {filename}]"
        return [
            Document(
                page_content=transcript,
                metadata={
                    "source": file_path,
                    "filename": filename,
                    "media_type": "audio",
                },
            )
        ]

    if ext in [".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"]:
        temp_audio = f"{file_path}.temp_audio.mp3"
        try:
            extract_audio_from_video(file_path, temp_audio)
            transcript = transcribe_audio_whisper(temp_audio)
        finally:
            if os.path.exists(temp_audio):
                try:
                    os.remove(temp_audio)
                except OSError:
                    pass
        if not transcript or not transcript.strip():
            transcript = f"[No audible speech detected in video file {filename}]"
        return [
            Document(
                page_content=transcript,
                metadata={
                    "source": file_path,
                    "filename": filename,
                    "media_type": "video",
                },
            )
        ]

    raise ValueError(
        f"Unsupported file format '{ext}'. Supported formats: PDF, CSV, TXT, MD, Audio (MP3/WAV/etc.), Video (MP4/MKV/etc.)."
    )


def get_session_collection_name(session_id: Optional[str] = None) -> str:
    """Generates a sanitized Chroma collection name for an isolated chat session.

    Args:
        session_id: Identifier of the chat session.

    Returns:
        Sanitized collection name string valid for Chroma.
    """
    if not session_id or not str(session_id).strip():
        return "sess_default"
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(session_id))
    name = f"sess_{cleaned}"
    if len(name) > 60:
        name = name[:60]
    return name


def clear_vector_store(vector_store: Chroma) -> Chroma:
    """Erases all documents from a Chroma vector store collection without deleting the database directory.

    Args:
        vector_store: The Chroma vector database instance to clear.

    Returns:
        The cleared Chroma vector database instance.
    """
    if vector_store is not None:
        try:
            vector_store.reset_collection()
        except Exception:
            existing_ids = vector_store.get().get("ids", [])
            if existing_ids:
                vector_store.delete(ids=existing_ids)
    return vector_store


def create_vector_store(
    file_paths: Union[str, List[str], None] = None,
    embedding_model=None,
    persist_directory: str = "chroma_db",
    vector_store: Optional[Chroma] = None,
    pdf_path: Optional[str] = None,
    collection_name: str = "multimodal_rag",
) -> Chroma:
    """Creates or updates a Chroma vector database with multimodal document chunks.

    Erases all existing documents from Chroma on refresh instead of deleting the directory,
    loads and parses all provided files across supported modalities, splits content into chunks,
    and inserts them into the collection.

    Args:
        file_paths: A single path or list of paths for uploaded files to index.
        embedding_model: Embedding model instance used for generating vector representations.
        persist_directory: Directory where Chroma database files are persisted.
        vector_store: Optional pre-existing Chroma vector store instance to reset and reuse.
        pdf_path: Deprecated argument kept for backwards compatibility.
        collection_name: Unique collection name for session-isolated vector indexing.

    Returns:
        The populated Chroma vector database instance.
    """
    if file_paths is None:
        if pdf_path is not None:
            paths = [pdf_path]
        else:
            paths = []
    elif isinstance(file_paths, str):
        paths = [file_paths]
    else:
        paths = list(file_paths)

    if vector_store is None:
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=persist_directory,
        )

    clear_vector_store(vector_store)

    documents = []
    for path in paths:
        docs = load_document_by_type(path)
        documents.extend(docs)

    if documents:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(documents)
        if chunks:
            source_counts = {}
            chunk_ids = []
            used_ids = set()
            for chunk in chunks:
                filename = str(chunk.metadata.get("filename") or os.path.basename(str(chunk.metadata.get("source", "document"))))
                stem = Path(filename).stem or "document"
                safe_stem = "".join(character.lower() if character.isalnum() else "_" for character in stem)
                safe_stem = safe_stem.strip("_") or "document"
                source_key = str(chunk.metadata.get("source", filename))
                index = source_counts.get(source_key, 0)
                source_counts[source_key] = index + 1
                chunk_id = f"{safe_stem}_chunk_{index:04d}"
                if chunk_id in used_ids:
                    duplicate_number = 2
                    candidate = f"{safe_stem}_{duplicate_number}_chunk_{index:04d}"
                    while candidate in used_ids:
                        duplicate_number += 1
                        candidate = f"{safe_stem}_{duplicate_number}_chunk_{index:04d}"
                    chunk_id = candidate
                used_ids.add(chunk_id)
                chunk.metadata["chunk_id"] = chunk_id
                chunk_ids.append(chunk_id)
            vector_store.add_documents(documents=chunks, ids=chunk_ids)

    return vector_store


def retrieve_chunks(
    query: str,
    vector_store: Chroma,
    k: int = 10,
) -> List[Document]:
    """Retrieves the top-k most similar chunks from the vector store with similarity scores.

    Args:
        query: The user search query or question.
        vector_store: The Chroma vector database instance.
        k: The maximum number of similar document chunks to retrieve.

    Returns:
        A list of Document objects with similarity_score recorded in their metadata.
    """
    docs = vector_store.similarity_search_with_score(
        query=query,
        k=k,
    )
    retrieved = []
    for doc, score in docs:
        doc.metadata["similarity_score"] = float(score)
        retrieved.append(doc)
    return retrieved


def rerank_chunks(
    query: str,
    docs: List[Document],
    top_k: int = 3,
) -> List[Document]:
    """Reranks retrieved document chunks using a CrossEncoder based on query relevance.

    Args:
        query: The user search query or question.
        docs: List of retrieved Document chunks to rerank.
        top_k: Number of highest-scoring documents to return.

    Returns:
        The top_k Document objects sorted by rerank_score in descending order.
    """
    if not docs:
        return []
    pairs = [(query, doc.page_content) for doc in docs]
    scores = _get_reranker().predict(pairs)
    for doc, score in zip(docs, scores):
        doc.metadata["rerank_score"] = float(score)
    sorted_docs = sorted(
        docs,
        key=lambda x: x.metadata.get("rerank_score", 0.0),
        reverse=True,
    )
    return sorted_docs[:top_k]


def generate_answer(
    llm,
    query: str,
    docs: List[Document],
) -> str:
    """Generates a concise answer based on multimodal context using a language model.

    Args:
        llm: LangChain compatible chat language model (e.g., ChatGroq).
        query: The user question.
        docs: List of reranked multimodal Document chunks.

    Returns:
        The generated answer string based strictly on the uploaded content.
    """
    if not docs:
        return "I couldn't find this information in the uploaded documents."

    formatted_context_chunks = []
    for doc in docs:
        filename = doc.metadata.get("filename", os.path.basename(doc.metadata.get("source", "Unknown")))
        media_type = doc.metadata.get("media_type", "document").upper()
        formatted_context_chunks.append(f"[{media_type} - {filename}]\n{doc.page_content}")
    context = "\n\n".join(formatted_context_chunks)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a Multimodal RAG Assistant.
Answer ONLY using the provided context from the uploaded documents (text, PDF, CSV, audio transcripts, video transcripts).
If the answer is not contained in the context, reply exactly:
"I couldn't find this information in the uploaded documents."
Never use your own knowledge.
Never guess.
Never answer questions unrelated to the uploaded documents.

Context:
{context}
""",
            ),
            (
                "human",
                "{query}",
            ),J
        ]
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "context": context,
            "query": query,
        }
    )
    return answer