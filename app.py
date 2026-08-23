import streamlit as st
import pandas as pd
import numpy as np
import torch

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="IR-QA | Information Extraction",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ---------- MAIN APP ---------- */

    .stApp {
        background:
            radial-gradient(
                circle at 10% 0%,
                rgba(92, 106, 255, 0.12),
                transparent 32%
            ),
            radial-gradient(
                circle at 90% 15%,
                rgba(0, 190, 170, 0.08),
                transparent 30%
            ),
            #080b12;
    }


    /* ---------- SIDEBAR ---------- */

    section[data-testid="stSidebar"] {
        background: #0c1018;
        border-right: 1px solid rgba(255,255,255,0.08);
    }


    /* ---------- HERO ---------- */

    .hero-label {
        color: #8794ff;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 20px;
    }

    .hero-title {
        color: #ffffff;
        font-size: 46px;
        font-weight: 800;
        line-height: 1.1;
        margin-top: 8px;
    }

    .hero-description {
        color: #929bab;
        font-size: 16px;
        line-height: 1.7;
        max-width: 850px;
        margin-top: 14px;
    }


    /* ---------- ANSWER CARD ---------- */

    .answer-box {
        background:
            linear-gradient(
                135deg,
                rgba(91,105,255,0.15),
                rgba(0,190,170,0.06)
            );

        border: 1px solid rgba(120,135,255,0.30);
        border-radius: 16px;
        padding: 28px;
        margin-top: 20px;
    }

    .answer-label {
        color: #94a0ff;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    .answer-value {
        color: #ffffff;
        font-size: 28px;
        font-weight: 700;
        line-height: 1.4;
        margin-top: 8px;
    }


    /* ---------- SOURCE CARD ---------- */

    .source-box {
        background: #0d121c;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 14px;
        padding: 22px;
        margin-top: 12px;
    }

    .source-text {
        color: #a2aaba;
        font-size: 14px;
        line-height: 1.8;
    }


    /* ---------- BUTTONS ---------- */

    .stButton > button {
        border-radius: 10px;
        min-height: 45px;
        font-weight: 700;
    }


    /* ---------- METRICS ---------- */

    div[data-testid="stMetric"] {
        background: #101622;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 14px;
    }


    /* ---------- FOOTER ---------- */

    .footer {
        text-align: center;
        color: #596274;
        font-size: 12px;
        padding: 40px 0 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD SQUAD V2 DATASET
# ============================================================

@st.cache_data(show_spinner=False)
def load_backend():

    dataset = load_dataset(
        "rajpurkar/squad_v2"
    )

    # Use validation split as the knowledge base
    df = pd.DataFrame(
        dataset["validation"]
    )

    # Remove rows without question/context
    df = df.dropna(
        subset=[
            "context",
            "question"
        ]
    )

    df = df.reset_index(
        drop=True
    )

    return df


# ============================================================
# CREATE TF-IDF RETRIEVAL INDEX
# ============================================================

@st.cache_resource(show_spinner=False)
def create_retrieval_index(df):

    # Combine:
    # Question + Title + Context
    #
    # This improves retrieval because SQuAD contains
    # multiple questions related to the same context.

    search_text = (
        df["question"]
        .fillna("")
        .astype(str)
        + " "
        + df["title"]
        .fillna("")
        .astype(str)
        + " "
        + df["context"]
        .fillna("")
        .astype(str)
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=80000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(
        search_text
    )

    return vectorizer, matrix


# ============================================================
# LOAD HUGGING FACE QA MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_qa_model():

    model_name = (
        "deepset/roberta-base-squad2"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name
    )

    model.eval()

    return tokenizer, model


# ============================================================
# INFORMATION EXTRACTION
# ============================================================

def extract_answer(
    question,
    context
):

    tokenizer, model = load_qa_model()

    encoded = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation="only_second",
        max_length=512,
        return_offsets_mapping=True
    )

    offset_mapping = encoded.pop(
        "offset_mapping"
    )

    sequence_ids = encoded.sequence_ids(0)

    context_indices = [
        i
        for i, value in enumerate(sequence_ids)
        if value == 1
    ]

    if not context_indices:

        return {
            "answer": "",
            "confidence": 0.0
        }

    with torch.no_grad():

        outputs = model(
            **encoded
        )

    start_logits = outputs.start_logits[0]
    end_logits = outputs.end_logits[0]

    # Only allow answer positions inside context

    valid_mask = torch.zeros_like(
        start_logits,
        dtype=torch.bool
    )

    valid_mask[
        context_indices
    ] = True

    start_logits = start_logits.masked_fill(
        ~valid_mask,
        -1e9
    )

    end_logits = end_logits.masked_fill(
        ~valid_mask,
        -1e9
    )

    start_probs = torch.softmax(
        start_logits,
        dim=0
    )

    end_probs = torch.softmax(
        end_logits,
        dim=0
    )

    # Candidate positions

    start_candidates = torch.topk(
        start_probs,
        k=min(
            20,
            len(context_indices)
        )
    )

    end_candidates = torch.topk(
        end_probs,
        k=min(
            20,
            len(context_indices)
        )
    )

    best_score = 0.0

    best_start = None
    best_end = None

    for start_index, start_probability in zip(
        start_candidates.indices.tolist(),
        start_candidates.values.tolist()
    ):

        for end_index, end_probability in zip(
            end_candidates.indices.tolist(),
            end_candidates.values.tolist()
        ):

            # End cannot come before start
            if end_index < start_index:
                continue

            # Limit answer length
            if end_index - start_index > 30:
                continue

            score = (
                start_probability
                * end_probability
            )

            if score > best_score:

                best_score = score
                best_start = start_index
                best_end = end_index

    if best_start is None:

        return {
            "answer": "",
            "confidence": 0.0
        }

    # Convert token positions to characters

    start_char = offset_mapping[
        0,
        best_start,
        0
    ].item()

    end_char = offset_mapping[
        0,
        best_end,
        1
    ].item()

    answer = context[
        start_char:end_char
    ].strip()

    confidence = float(
        np.sqrt(best_score)
    )

    return {
        "answer": answer,
        "confidence": confidence
    }


# ============================================================
# INITIALIZE BACKEND
# ============================================================

try:

    with st.spinner(
        "Loading SQuAD v2 knowledge base..."
    ):

        df = load_backend()

    with st.spinner(
        "Building information retrieval index..."
    ):

        vectorizer, document_matrix = (
            create_retrieval_index(df)
        )

except Exception as error:

    st.error(
        f"Backend initialization failed: {error}"
    )

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## 🔎 IR-QA"
    )

    st.caption(
        "Information Retrieval & Extraction"
    )

    st.divider()

    st.markdown(
        "### System"
    )

    st.success(
        "● System Online"
    )

    st.divider()

    st.markdown(
        "### Technology"
    )

    st.write(
        "**Information Retrieval**"
    )

    st.caption(
        "TF-IDF + Cosine Similarity"
    )

    st.write(
        "**Information Extraction**"
    )

    st.caption(
        "RoBERTa SQuAD2"
    )

    st.write(
        "**Framework**"
    )

    st.caption(
        "Hugging Face Transformers"
    )

    st.write(
        "**Interface**"
    )

    st.caption(
        "Streamlit"
    )

    st.divider()

    st.markdown(
        "### Knowledge Base"
    )

    st.metric(
        "Indexed Questions",
        f"{len(df):,}"
    )

    st.caption(
        "SQuAD v2 validation split"
    )

    st.divider()

    st.markdown(
        "### Pipeline"
    )

    st.caption(
        "Question → Retrieval → Context → "
        "Transformer → Answer"
    )


# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    '<div class="hero-label">'
    'INFORMATION EXTRACTION SYSTEM'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-title">'
    'Ask your knowledge base.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-description">'
    'Ask a natural-language question and the system will '
    'automatically retrieve the most relevant information '
    'from the SQuAD v2 knowledge base and extract the answer '
    'using a Hugging Face Transformer.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# QUESTION SECTION
# ============================================================

st.markdown(
    "### 💬 Ask a Question"
)

st.caption(
    "The context is automatically retrieved from the backend "
    "dataset. You only need to enter a question."
)


# ============================================================
# QUESTION INPUT
# ============================================================

question = st.text_input(
    "Question",
    placeholder=(
        "Example: What was the name of Beyoncé's first solo album?"
    ),
    label_visibility="collapsed"
)


# ============================================================
# EXAMPLE QUESTIONS
# ============================================================

st.markdown(
    "##### Try an example"
)

col1, col2, col3 = st.columns(3)

examples = [
    "What was the name of Beyoncé's first solo album?",
    "After her second solo album, what happened?",
    "Which artist did Beyoncé marry?"
]


if "selected_question" not in st.session_state:

    st.session_state.selected_question = ""


with col1:

    if st.button(
        examples[0],
        use_container_width=True
    ):

        st.session_state.selected_question = (
            examples[0]
        )

        st.rerun()


with col2:

    if st.button(
        examples[1],
        use_container_width=True
    ):

        st.session_state.selected_question = (
            examples[1]
        )

        st.rerun()


with col3:

    if st.button(
        examples[2],
        use_container_width=True
    ):

        st.session_state.selected_question = (
            examples[2]
        )

        st.rerun()


if st.session_state.selected_question:

    question = (
        st.session_state.selected_question
    )

    st.info(
        f"Selected question: {question}"
    )


# ============================================================
# SEARCH BUTTON
# ============================================================

st.write("")

search_button = st.button(
    "🔎  Search Knowledge Base",
    type="primary",
    use_container_width=True
)


# ============================================================
# MAIN QUESTION ANSWERING PIPELINE
# ============================================================

if search_button:

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

        st.stop()


    # ========================================================
    # STEP 1
    # INFORMATION RETRIEVAL
    # ========================================================

    with st.spinner(
        "Searching the SQuAD v2 knowledge base..."
    ):

        question_vector = vectorizer.transform(
            [question]
        )

        similarities = cosine_similarity(
            question_vector,
            document_matrix
        )[0]

        top_indices = np.argsort(
            similarities
        )[-5:][::-1]

        best_index = top_indices[0]

        selected_row = df.iloc[
            best_index
        ]

        context = selected_row[
            "context"
        ]

        source_question = selected_row[
            "question"
        ]

        title = selected_row[
            "title"
        ]

        retrieval_score = float(
            similarities[
                best_index
            ]
        )


    # ========================================================
    # STEP 2
    # INFORMATION EXTRACTION
    # ========================================================

    with st.spinner(
        "Extracting answer with RoBERTa..."
    ):

        result = extract_answer(
            question,
            context
        )

    answer = result[
        "answer"
    ]

    confidence = result[
        "confidence"
    ]


    # ========================================================
    # ANSWER RESULT
    # ========================================================

    st.markdown(
        "### ✅ Extracted Answer"
    )

    if answer:

        st.success(
            answer
        )

    else:

        st.warning(
            "No confident answer was found "
            "in the retrieved context."
        )


    # ========================================================
    # METRICS
    # ========================================================

    st.write("")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Answer Confidence",
            f"{confidence * 100:.2f}%"
        )

    with metric2:

        st.metric(
            "Retrieval Similarity",
            f"{retrieval_score * 100:.2f}%"
        )

    with metric3:

        st.metric(
            "Retrieved Record",
            f"#{best_index + 1}"
        )


    # ========================================================
    # RETRIEVED INFORMATION
    # ========================================================

    st.markdown(
        "### 📚 Retrieved Information"
    )

    st.caption(
        "Automatically retrieved from the SQuAD v2 backend."
    )

    st.write(
        "**Topic:**",
        title
    )

    st.write(
        "**Matched Dataset Question:**",
        source_question
    )

    st.markdown(
        "**Retrieved Context:**"
    )

    st.info(
        context
    )


    # ========================================================
    # TOP RETRIEVED RECORDS
    # ========================================================

    with st.expander(
        "View top retrieved records"
    ):

        rows = []

        for rank, index in enumerate(
            top_indices,
            start=1
        ):

            rows.append(
                {
                    "Rank": rank,

                    "Similarity":
                        f"{similarities[index] * 100:.2f}%",

                    "Question":
                        df.iloc[index]["question"],

                    "Topic":
                        df.iloc[index]["title"],

                    "Context":
                        df.iloc[index]["context"][:300]
                        + "..."
                }
            )

        result_df = pd.DataFrame(
            rows
        )

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# HOW IT WORKS
# ============================================================

st.divider()

st.markdown(
    "### How the system works"
)

step1, step2, step3 = st.columns(3)

with step1:

    st.markdown(
        "#### 01 · Retrieve"
    )

    st.write(
        "TF-IDF searches the SQuAD v2 questions, titles "
        "and contexts to identify relevant information."
    )


with step2:

    st.markdown(
        "#### 02 · Understand"
    )

    st.write(
        "The retrieved context and user question are "
        "processed by the RoBERTa SQuAD2 Transformer."
    )


with step3:

    st.markdown(
        "#### 03 · Extract"
    )

    st.write(
        "The Transformer identifies the answer span "
        "directly inside the retrieved context."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">'
    'IR-Based Question Answering · SQuAD v2 · '
    'Hugging Face Transformers'
    '</div>',
    unsafe_allow_html=True
)