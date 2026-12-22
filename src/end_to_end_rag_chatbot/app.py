import hashlib
import os
import tempfile
import time
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

if hf_token := os.getenv("HF_TOKEN"):
    os.environ["HF_TOKEN"] = hf_token

MODEL_OPTIONS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

SUGGESTIONS = {
    ":material/summarize: Summarize this document": "Give me a concise summary of the uploaded documents.",
    ":material/checklist: Key takeaways": "What are the main takeaways and key points from the documents?",
    ":material/topic: Main topics": "List the main topics and sections covered in the documents.",
    ":material/lightbulb: Important conclusions": "What are the most important conclusions or recommendations?",
}

CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given a chat history and the latest user question which might reference "
    "context in the chat history, formulate a standalone question which can be "
    "understood without the chat history. Do NOT answer the question, just "
    "reformulate it if needed and otherwise return it as is."
)

QA_SYSTEM_PROMPT = (
    "You are a helpful assistant for question-answering tasks over uploaded PDF documents. "
    "Use the following pieces of retrieved context to answer the question accurately. "
    "If you don't know the answer from the context, say that you don't know. "
    "Keep the answer clear, well-structured, and concise.\n\n"
    "{context}"
)

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF RAG assistant",
    page_icon=":material/chat:",
    layout="centered",
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Indexing uploaded PDFs...")
def build_retriever(file_payloads: tuple[tuple[str, bytes], ...]):
    documents = []
    for file_name, content in file_payloads:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            loader = PyMuPDFLoader(tmp_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source_name"] = file_name
            documents.extend(docs)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=load_embeddings(),
        collection_name=f"rag_{hashlib.sha256(str([f for f, _ in file_payloads]).encode()).hexdigest()[:12]}",
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4}), len(documents), len(splits)


def build_rag_chain(api_key: str, model_name: str, retriever):
    llm = ChatGroq(groq_api_key=api_key, model_name=model_name)

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", QA_SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


def format_sources(docs) -> list[dict]:
    sources = []
    for doc in docs:
        page = doc.metadata.get("page")
        page_label = f"Page {page + 1}" if isinstance(page, int) else "Page ?"
        excerpt = " ".join(doc.page_content.split())
        if len(excerpt) > 320:
            excerpt = excerpt[:320].rstrip() + "..."
        sources.append(
            {
                "name": doc.metadata.get("source_name", "Document"),
                "page": page_label,
                "excerpt": excerpt,
            }
        )
    return sources


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
chats: dict[str, list[dict]] = st.session_state.setdefault("chats", {})
histories: dict[str, ChatMessageHistory] = st.session_state.setdefault("histories", {})
open_id: str = st.session_state.setdefault("chat_id", uuid.uuid4().hex)
messages = chats.setdefault(open_id, [])


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in histories:
        histories[session_id] = ChatMessageHistory()
    return histories[session_id]


def open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def new_chat() -> None:
    if chats[st.session_state.chat_id]:
        st.session_state.chat_id = uuid.uuid4().hex


def delete_chat(chat_id: str) -> None:
    chats.pop(chat_id, None)
    histories.pop(chat_id, None)
    if st.session_state.chat_id == chat_id:
        st.session_state.chat_id = next(iter(chats), uuid.uuid4().hex)
        chats.setdefault(st.session_state.chat_id, [])


def retry_last() -> None:
    st.session_state.retry = True


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/forum: PDF assistant")
    st.button(
        "New chat",
        icon=":material/edit_square:",
        width="stretch",
        on_click=new_chat,
    )

    st.space("small")
    st.caption("Model settings")
    env_api_key = os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API key",
        value=env_api_key,
        type="password",
        placeholder="gsk_...",
        icon=":material/key:",
        help="Loaded from GROQ_API_KEY in .env if present.",
    )
    model_name = st.selectbox(
        "Model",
        options=MODEL_OPTIONS,
        index=0,
        help="Choose a Groq model for answering questions.",
    )

    st.space("small")
    st.caption("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    retriever = None
    doc_count = 0
    chunk_count = 0
    if uploaded_files:
        payloads = tuple((f.name, f.getvalue()) for f in uploaded_files)
        retriever, doc_count, chunk_count = build_retriever(payloads)
        st.caption(
            f":green-badge[:material/check_circle: {len(uploaded_files)} file"
            f"{'s' if len(uploaded_files) != 1 else ''}] "
            f":gray-badge[{doc_count} pages] :gray-badge[{chunk_count} chunks]"
        )
    else:
        st.caption("No PDFs uploaded yet.")

    non_empty_chats = [(cid, chat) for cid, chat in reversed(chats.items()) if chat]
    if non_empty_chats:
        st.space("small")
        st.caption("Recent chats")
        with st.container(gap=None):
            for cid, chat in non_empty_chats:
                title = chat[0]["content"][:40]
                row = st.container(horizontal=True, vertical_alignment="center", gap="xsmall")
                with row:
                    st.button(
                        f"**{title}**" if cid == open_id else title,
                        type="tertiary",
                        wrap=False,
                        width="stretch",
                        key=f"chat_{cid}",
                        on_click=open_chat,
                        args=(cid,),
                    )
                    st.button(
                        "",
                        icon=":material/delete:",
                        type="tertiary",
                        help="Delete chat",
                        key=f"del_{cid}",
                        on_click=delete_chat,
                        args=(cid,),
                    )


# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.title("Chat with your PDFs", icon=":material/auto_awesome:")
if uploaded_files and api_key:
    st.caption(
        f"Ask follow-up questions across {len(uploaded_files)} uploaded "
        f"document{'s' if len(uploaded_files) != 1 else ''} using `{model_name}`."
    )
else:
    st.caption("Upload PDF documents and ask grounded follow-up questions with source citations.")


# ---------------------------------------------------------------------------
# Empty / setup state
# ---------------------------------------------------------------------------
ready = bool(api_key and retriever is not None)

if not ready:
    with st.container(border=True):
        st.subheader("Get started", icon=":material/rocket_launch:")
        key_state = ":green[:material/check_circle:]" if api_key else ":orange[:material/radio_button_unchecked:]"
        pdf_state = ":green[:material/check_circle:]" if retriever is not None else ":orange[:material/radio_button_unchecked:]"
        st.markdown(f"{key_state} **Step 1:** Enter your Groq API key in the sidebar (or set `GROQ_API_KEY` in `.env`).")
        st.markdown(f"{pdf_state} **Step 2:** Upload one or more PDF files in the sidebar.")
    st.stop()


# ---------------------------------------------------------------------------
# Chat history & retry handling
# ---------------------------------------------------------------------------
prompt = st.chat_input("Ask a question about your PDFs...", submit_mode="stop")

stopped = bool(messages) and messages[-1]["role"] == "user"
retrying = not prompt and stopped and st.session_state.pop("retry", False)
if retrying:
    prompt = messages[-1]["content"]

for msg in messages:
    avatar = ":material/person:" if msg["role"] == "user" else ":material/smart_toy:"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant" and (steps := msg.get("steps")):
            seconds = msg.get("seconds", 0)
            label = f"Thought for {seconds} second{'s' if seconds != 1 else ''}"
            with st.status(label, type="compact", state="complete"):
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if sources := msg.get("sources"):
                with st.expander(f"Sources ({len(sources)})", icon=":material/description:"):
                    for idx, src in enumerate(sources, start=1):
                        st.markdown(f"**{idx}. {src['name']}** — {src['page']}")
                        st.caption(src["excerpt"])
            st.feedback(
                "thumbs",
                key=f"feedback_{msg['id']}",
                persist_state="session",
            )

if not prompt and stopped:
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.caption("This response was interrupted.")
        st.button(
            "Try again",
            icon=":material/refresh:",
            type="tertiary",
            on_click=retry_last,
        )

# Suggestion chips when conversation is empty
if not messages and not prompt:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Try asking",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key=f"suggestions_{open_id}",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
        suggestions_slot.empty()


# ---------------------------------------------------------------------------
# Handle new prompt
# ---------------------------------------------------------------------------
if prompt:
    if not retrying:
        messages.append(
            {
                "id": uuid.uuid4().hex,
                "role": "user",
                "content": prompt,
            }
        )
        # Move active chat to the end so sidebar lists most recent first
        chats[open_id] = chats.pop(open_id)
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        start_time = time.perf_counter()
        retrieved_sources: list[dict] = []
        steps_log: list[dict] = []

        try:
            rag_chain = build_rag_chain(api_key, model_name, retriever)
            conversational_chain = RunnableWithMessageHistory(
                rag_chain,
                get_session_history,
                input_messages_key="input",
                history_messages_key="chat_history",
                output_messages_key="answer",
            )

            with st.status(":shimmer[Thinking]", type="compact") as thinking:
                search_status = thinking.status("Searching uploaded PDFs", type="step")
                stream_iter = conversational_chain.stream(
                    {"input": prompt},
                    config={"configurable": {"session_id": open_id}},
                )

                def token_generator():
                    for chunk in stream_iter:
                        if "context" in chunk and not retrieved_sources:
                            docs = chunk["context"]
                            retrieved_sources.extend(format_sources(docs))
                            pages = ", ".join(
                                dict.fromkeys(f"{s['name']} ({s['page']})" for s in retrieved_sources)
                            )
                            detail = (
                                f"Found **{len(retrieved_sources)}** relevant passages: {pages}."
                                if retrieved_sources
                                else "No matching passages found."
                            )
                            search_status.markdown(detail)
                            search_status.update(state="complete")
                            steps_log.append(
                                {"label": "Searching uploaded PDFs", "detail": detail}
                            )
                        if "answer" in chunk and chunk["answer"]:
                            yield chunk["answer"]

                gen = token_generator()
                first_token = next(gen, "")
                if not steps_log:
                    detail = "Retrieved context from your uploaded documents."
                    search_status.markdown(detail)
                    search_status.update(state="complete")
                    steps_log.append({"label": "Searching uploaded PDFs", "detail": detail})

                elapsed = max(1, round(time.perf_counter() - start_time))
                thinking.update(
                    label=f"Thought for {elapsed} second{'s' if elapsed != 1 else ''}",
                    state="complete",
                )

            def full_stream():
                if first_token:
                    yield first_token
                yield from gen

            answer = st.write_stream(full_stream(), cursor=":primary[▍]")
            answer_text = answer if isinstance(answer, str) else "".join(answer)

            if retrieved_sources:
                with st.expander(f"Sources ({len(retrieved_sources)})", icon=":material/description:"):
                    for idx, src in enumerate(retrieved_sources, start=1):
                        st.markdown(f"**{idx}. {src['name']}** — {src['page']}")
                        st.caption(src["excerpt"])

            msg_id = uuid.uuid4().hex
            messages.append(
                {
                    "id": msg_id,
                    "role": "assistant",
                    "content": answer_text,
                    "sources": retrieved_sources,
                    "steps": steps_log,
                    "seconds": elapsed,
                }
            )
            st.rerun()

        except Exception as exc:
            st.error(
                f"Could not generate a response: {exc}",
                icon=":material/error:",
                title="Request failed",
            )
