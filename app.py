
import hashlib
from pathlib import Path

import streamlit as st

from rag_pipeline import RAGPipeline


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"

MAX_FILE_SIZE = 20 * 1024 * 1024


st.set_page_config(
    page_title="VVITU Academic RAG Assistant",
    page_icon="🎓",
    layout="wide"
)


@st.cache_resource(show_spinner=False)
def get_cached_rag_pipeline(file_signature):
    """
    Build the RAG pipeline once for a given set of PDF files.
    Reuse the cached pipeline when the same files are processed again.
    """
    rag = RAGPipeline()
    rag.process_documents()
    return rag


def calculate_file_signature(files):
    """Create a unique signature for the uploaded PDF files."""
    hasher = hashlib.sha256()

    for filename, content in sorted(files.items()):
        hasher.update(filename.encode("utf-8"))
        hasher.update(content)

    return hasher.hexdigest()


def get_unique_sources(sources):
    """Remove duplicate document and page combinations."""
    unique = []
    seen = set()

    for source in sources:
        key = (
            source["document"],
            source["page"]
        )

        if key not in seen:
            seen.add(key)
            unique.append(source)

    return unique


# Session state initialization
if "rag" not in st.session_state:
    st.session_state.rag = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# Application heading
st.title("🎓 VVITU Academic RAG Assistant")
st.caption("Ask questions from uploaded academic documents.")


# Sidebar
with st.sidebar:

    st.header("📚 Document Management")

    uploaded_files = st.file_uploader(
        "Upload academic PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.caption("Maximum size: 20 MB per PDF.")

    if uploaded_files:
        for file in uploaded_files:
            st.write(f"📄 {file.name}")

    if st.button(
        "Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        elif any(file.size > MAX_FILE_SIZE for file in uploaded_files):
            st.error("Each PDF must be 20 MB or smaller.")

        else:
            try:
                DOCUMENTS_DIR.mkdir(
                    parents=True,
                    exist_ok=True
                )

                pdf_contents = {}

                for file in uploaded_files:
                    filename = Path(file.name).name
                    content = file.getvalue()

                    if not filename.lower().endswith(".pdf"):
                        raise ValueError("Only PDF files are allowed.")

                    pdf_contents[filename] = content

                # Remove previous PDFs.
                for old_file in DOCUMENTS_DIR.glob("*.pdf"):
                    old_file.unlink()

                # Save the uploaded PDFs.
                for filename, content in pdf_contents.items():
                    (
                        DOCUMENTS_DIR / filename
                    ).write_bytes(content)

                # Identify this exact collection of PDFs.
                file_signature = calculate_file_signature(
                    pdf_contents
                )

                with st.spinner(
                    "Processing documents. Please wait..."
                ):
                    rag = get_cached_rag_pipeline(
                        file_signature
                    )

                st.session_state.rag = rag

                st.session_state.processed_files = list(
                    pdf_contents.keys()
                )

                st.session_state.chat_history = []

                st.success(
                    "Documents processed successfully!"
                )

            except Exception as error:
                st.error(
                    f"Processing failed: {error}"
                )


    # Processed documents
    if st.session_state.processed_files:

        st.divider()
        st.subheader("Processed Documents")

        for name in st.session_state.processed_files:
            st.write(f"✅ {name}")


    # Clear chat
    if st.button(
        "Clear Chat",
        use_container_width=True
    ):
        st.session_state.chat_history = []
        st.rerun()


    # Clear documents
    if st.button(
        "Clear Documents",
        use_container_width=True
    ):

        st.session_state.rag = None
        st.session_state.processed_files = []
        st.session_state.chat_history = []

        if DOCUMENTS_DIR.exists():
            for file in DOCUMENTS_DIR.glob("*.pdf"):
                file.unlink()

        st.rerun()


# Main chat interface
if st.session_state.rag is None:

    st.info(
        "Upload your academic PDFs and click "
        "Process Documents to begin."
    )

else:

    st.success(
        "Academic documents are ready. Ask your question below."
    )

    # Display previous conversation
    for entry in st.session_state.chat_history:

        with st.chat_message(entry["role"]):

            st.markdown(entry["content"])

            if entry.get("sources"):

                with st.expander("View Sources"):

                    for source in entry["sources"]:
                        st.write(
                            f"📄 {source['document']} "
                            f"— Page {source['page']}"
                        )


    # New question
    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)


        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    result = st.session_state.rag.ask(
                        question
                    )

                answer = result["answer"]

                sources = get_unique_sources(
                    result.get("sources", [])
                )

                st.markdown(answer)

                if sources:

                    with st.expander(
                        "View Sources",
                        expanded=True
                    ):

                        for source in sources:
                            st.write(
                                f"📄 {source['document']} "
                                f"— Page {source['page']}"
                            )


                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })


            except Exception as error:

                error_message = (
                    f"Unable to generate answer: {error}"
                )

                st.error(error_message)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
