
import streamlit as st

from sentence_transformers import SentenceTransformer
from src.document_processor import process_pdf
from src.embedding_engine import generate_embeddings
from src.retrieval_engine import retrieve_chunks
from src.answer_engine import generate_answer
from src.quiz_ui import render_quiz
from src.revision_ui import render_revision


# PAGE CONFIGURATION

st.set_page_config(
    page_title="StudyMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CUSTOM STYLING

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(135deg, #1E293B, #312E81);
    padding: 35px;
    border: 1px solid #475569;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #F8FAFC;
    font-size: 38px;
    margin: 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 17px;
    margin-top: 12px;
}

.feature-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 22px;
    min-height: 175px;
    margin-bottom: 15px;
}

.feature-card h3 {
    color: #A78BFA;
    font-size: 21px;
}

.feature-card p {
    color: #CBD5E1;
    font-size: 15px;
}

.local-badge {
    display: inline-block;
    background: #14532D;
    color: #BBF7D0;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: bold;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding: 20px;
    margin-top: 25px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stMetric"] {
    background: #1E293B;
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stChatMessage"] {
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)


# LOAD LOCAL EMBEDDING MODEL

@st.cache_resource
def load_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu",
        local_files_only=True
    )


model = load_model()


# SESSION STATE

defaults = {
    "chunks": [],
    "embeddings": None,
    "messages": [],
    "documents": [],
    "quiz": [],
    "quiz_submitted": False,
    "quiz_sources": [],
    "quiz_final_answers": [],
    "revision_notes": "",
    "revision_topic": "",
    "revision_sources": []
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# SIDEBAR

with st.sidebar:

    st.title("📚 StudyMind AI")

    st.caption("Your personal academic assistant")

    st.markdown(
        '<span class="local-badge">LOCAL AI</span>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Navigation")

    study_mode = st.radio(
        "Choose Study Mode",
        [
            "Chat Mode",
            "Quiz Mode",
            "Revision Mode"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("📂 Knowledge Base")

    files = st.file_uploader(
        "Upload study materials",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        type="primary",
        use_container_width=True
    ):

        if not files:

            st.warning("Please upload a PDF first.")

        else:

            with st.spinner("Building your knowledge base..."):

                try:

                    chunks = []
                    documents = []
                    unreadable = []

                    for file in files:

                        file.seek(0)

                        document_chunks = process_pdf(
                            file,
                            file.name
                        )

                        if document_chunks:

                            chunks.extend(document_chunks)
                            documents.append(file.name)

                        else:

                            unreadable.append(file.name)

                    if not chunks:

                        raise ValueError(
                            "No readable text found "
                            "in the uploaded PDFs."
                        )

                    embeddings = generate_embeddings(
                        chunks,
                        model
                    )

                    st.session_state.chunks = chunks
                    st.session_state.embeddings = embeddings
                    st.session_state.documents = documents
                    st.session_state.messages = []
                    st.session_state.quiz = []
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_sources = []
                    st.session_state.quiz_final_answers = []
                    st.session_state.revision_notes = ""
                    st.session_state.revision_topic = ""
                    st.session_state.revision_sources = []

                    for key in list(st.session_state.keys()):

                        if key.startswith("quiz_answer_"):
                            del st.session_state[key]

                    st.success("Knowledge base ready!")

                    if unreadable:

                        st.warning(
                            "Skipped unreadable PDFs: "
                            + ", ".join(unreadable)
                        )

                except Exception as error:

                    st.error(str(error))

    if st.session_state.documents:

        st.caption("ACTIVE DOCUMENTS")

        for document in st.session_state.documents:

            st.write("📄 " + document)

    col1, col2 = st.columns(2)

    col1.metric(
        "Documents",
        len(st.session_state.documents)
    )

    col2.metric(
        "Chunks",
        len(st.session_state.chunks)
    )

    st.divider()

    mode = "General"

    if study_mode == "Chat Mode":

        st.subheader("⚙️ Answer Settings")

        mode = st.selectbox(
            "Answer Format",
            [
                "General",
                "2 Marks",
                "8 Marks",
                "16 Marks"
            ]
        )

        if st.button(
            "Clear Conversation",
            use_container_width=True
        ):

            st.session_state.messages = []
            st.rerun()

    st.divider()

    st.subheader("System Information")

    st.caption("AI Model: Qwen2.5 3B")
    st.caption("Embeddings: MiniLM-L6-v2")
    st.caption("Search: Hybrid Retrieval")
    st.caption("Processing: Local CPU")

    st.divider()

    st.caption("StudyMind AI | Version 1.0")


# MAIN HEADER

st.markdown("""
<div class="hero">
    <span class="local-badge">LOCAL AI • DOCUMENT INTELLIGENCE</span>
    <h1>StudyMind AI</h1>
    <p>
        Learn smarter. Revise better.<br>
        Transform your study materials into intelligent
        answers, interactive quizzes and personalized notes.
    </p>
</div>
""", unsafe_allow_html=True)


# FEATURE OVERVIEW

if not st.session_state.chunks:

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="feature-card">
            <h3>💬 AI Chat</h3>
            <p>
                Ask questions from your documents
                and receive source-grounded explanations
                in exam-oriented formats.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">
            <h3>📝 Smart Quiz</h3>
            <p>
                Generate interactive multiple-choice
                questions and evaluate your understanding
                with instant feedback.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="feature-card">
            <h3>📖 Revision Notes</h3>
            <p>
                Create structured study notes
                and download them for convenient
                exam preparation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Get Started")

    st.info(
        "1. Upload your PDF documents using the sidebar.\n\n"
        "2. Click Process Documents.\n\n"
        "3. Choose Chat, Quiz or Revision Mode."
    )

    st.caption(
        "Document processing and AI generation "
        "are performed locally."
    )


# QUIZ MODE

elif study_mode == "Quiz Mode":

    render_quiz(model)


# REVISION MODE

elif study_mode == "Revision Mode":

    render_revision(model)


# CHAT MODE

else:

    st.subheader("💬 Academic AI Assistant")

    st.caption(
        "Ask questions based on your active knowledge base."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Active Documents",
        len(st.session_state.documents)
    )

    col2.metric(
        "Indexed Chunks",
        len(st.session_state.chunks)
    )

    col3.metric(
        "Questions Asked",
        sum(
            message["role"] == "user"
            for message in st.session_state.messages
        )
    )

    st.divider()

    if not st.session_state.messages:

        st.info(
            "Your knowledge base is ready! "
            "Ask your first question below."
        )

    def display_evidence(results):

        if results:

            with st.expander("🔍 View Retrieved Evidence"):

                for i, result in enumerate(results, start=1):

                    st.markdown(
                        f"**Source {i}: "
                        f"{result['document']} — "
                        f"Page {result['page']}**"
                    )

                    st.caption(
                        f"Semantic: {result['semantic_score']:.4f}"
                        f" | Keyword: {result['keyword_score']:.4f}"
                        f" | Hybrid: {result['score']:.4f}"
                    )

                    st.write(result["text"])

                    st.divider()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                display_evidence(
                    message.get("evidence", [])
                )

    query = st.chat_input(
        "Ask a question from your study materials..."
    )

    if query:

        history = st.session_state.messages

        search_query = query

        follow_up_prefixes = (
            "what about",
            "what are its",
            "what is its",
            "explain more",
            "give an example",
            "give examples",
            "its ",
            "advantages",
            "disadvantages",
            "applications",
            "how does it",
            "why is it",
            "can you elaborate"
        )

        if (
            len(history) >= 2
            and query.lower().strip().startswith(
                follow_up_prefixes
            )
        ):

            previous_question = history[-2].get(
                "search_query",
                history[-2]["content"]
            )

            search_query = (
                previous_question
                + "\nFollow-up: "
                + query
            )

        with st.chat_message("user"):

            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching your knowledge base..."
            ):

                try:

                    results = retrieve_chunks(
                        search_query,
                        model,
                        st.session_state.chunks,
                        st.session_state.embeddings,
                        top_k=5
                    )

                    answer = generate_answer(
                        search_query,
                        results,
                        mode
                    )

                    st.markdown(answer)

                    display_evidence(results)

                    history.append({
                        "role": "user",
                        "content": query,
                        "search_query": search_query
                    })

                    history.append({
                        "role": "assistant",
                        "content": answer,
                        "evidence": results
                    })

                    st.rerun()

                except Exception as error:

                    st.error(str(error))


# FOOTER

st.markdown("""
<div class="footer">
    StudyMind AI v1.0<br>
    Local AI • Hybrid RAG • Academic Intelligence<br><br>
    Developed by Shruti K A
</div>
""", unsafe_allow_html=True)

st.caption(
    "AI-generated content may contain errors. "
    "Verify important information with your original documents."
)
