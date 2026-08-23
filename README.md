# IR-Based Question Answering & Information Extraction System

## 1. Project Title

**IR-Based Question Answering and Information Extraction System using
Hugging Face Transformers**

------------------------------------------------------------------------

## 2. Project Overview

This project is an Information Retrieval (IR) based Question Answering
and Information Extraction system.

The system allows a user to enter a natural-language question without
manually providing a document or context. The application automatically
searches a backend knowledge base created from the **SQuAD v2 dataset**,
retrieves the most relevant information, and then uses a **Hugging Face
Transformer model** to extract the answer directly from the retrieved
context.

The application is implemented using **Python and Streamlit** and
combines traditional Information Retrieval with modern Transformer-based
Natural Language Processing.

### Main workflow

``` text
User Question
      |
      v
SQuAD v2 Knowledge Base
      |
      v
TF-IDF Vectorization
      |
      v
Cosine Similarity Retrieval
      |
      v
Most Relevant Context
      |
      v
RoBERTa SQuAD2 Model
      |
      v
Answer Span Extraction
      |
      v
Answer + Confidence + Source Context
```

------------------------------------------------------------------------

## 3. Problem Statement

Traditional question-answering systems often require users to manually
provide a document or context before asking a question.

This project solves that limitation by creating a backend knowledge base
from an existing Question Answering dataset.

The user only needs to provide a question. The system:

1.  Searches the knowledge base.
2.  Retrieves relevant information.
3.  Uses a Transformer model to understand the question and context.
4.  Extracts the answer.
5.  Displays the answer, confidence, retrieval similarity, and source
    context.

------------------------------------------------------------------------

## 4. Objectives

The main objectives are:

-   To build an Information Retrieval based Question Answering system.
-   To automatically retrieve relevant context from a backend dataset.
-   To use TF-IDF for document/question retrieval.
-   To use cosine similarity for ranking retrieved records.
-   To use a Hugging Face Transformer for extractive Question Answering.
-   To extract answer spans directly from retrieved text.
-   To provide answer confidence information.
-   To display the retrieved source context for transparency.
-   To develop a simple and professional web interface using Streamlit.
-   To demonstrate the integration of Information Retrieval and
    Information Extraction.

------------------------------------------------------------------------

## 5. Key Features

### 5.1 Natural Language Questions

Users can ask questions using normal natural language.

Example:

``` text
What was the name of Beyoncé's first solo album?
```

------------------------------------------------------------------------

### 5.2 Automatic Context Retrieval

The user does not need to paste a document.

The system automatically retrieves the relevant context from the SQuAD
v2 backend knowledge base.

------------------------------------------------------------------------

### 5.3 Information Retrieval

The system uses:

-   TF-IDF Vectorization
-   Cosine Similarity

The search index is created using:

``` text
Question + Title + Context
```

This helps the system find records that are relevant to the user's
question.

------------------------------------------------------------------------

### 5.4 Transformer-Based Information Extraction

After retrieving the context, the system uses:

``` text
deepset/roberta-base-squad2
```

The model is a RoBERTa-based extractive Question Answering model
fine-tuned on SQuAD 2.0.

------------------------------------------------------------------------

### 5.5 Answer Confidence

The application displays an estimated answer confidence score.

Example:

``` text
Answer Confidence: 82.41%
```

------------------------------------------------------------------------

### 5.6 Retrieval Similarity

The application also displays the similarity between the user's question
and the retrieved knowledge-base record.

Example:

``` text
Retrieval Similarity: 74.20%
```

------------------------------------------------------------------------

### 5.7 Source Context

The application displays the context used by the Transformer to produce
the answer.

This improves transparency and makes it possible for the user to verify
where the answer came from.

------------------------------------------------------------------------

### 5.8 Top Retrieved Records

The application can display the top retrieved records, including:

-   Rank
-   Similarity
-   Question
-   Topic
-   Context

------------------------------------------------------------------------

### 5.9 Professional Web Interface

The interface is implemented using Streamlit and includes:

-   Dark professional UI
-   Sidebar system information
-   Knowledge-base statistics
-   Question input
-   Example questions
-   Answer display
-   Confidence metrics
-   Retrieved context
-   Retrieval results
-   System architecture explanation

------------------------------------------------------------------------

## 6. Technologies Used

  Technology                  Purpose
  --------------------------- --------------------------------------
  Python                      Main programming language
  Streamlit                   Web interface
  Hugging Face Datasets       Dataset loading
  Hugging Face Transformers   Transformer-based Question Answering
  RoBERTa                     Answer extraction
  PyTorch                     Deep learning model execution
  Scikit-learn                TF-IDF and cosine similarity
  Pandas                      Dataset processing
  NumPy                       Numerical operations

------------------------------------------------------------------------

## 7. Dataset

### SQuAD v2

The project uses the **Stanford Question Answering Dataset version 2
(SQuAD v2)**.

The dataset contains questions, contexts, and answer information. SQuAD
v2 also contains questions for which an answer may not be present in the
provided context.

The project loads the dataset directly using the Hugging Face `datasets`
library.

Dataset identifier:

``` text
rajpurkar/squad_v2
```

The application uses the **validation split** as its backend knowledge
base.

### Important fields

The dataset contains fields such as:

``` text
id
title
context
question
answers
```

The `answers` field contains information such as:

``` text
text
answer_start
```

------------------------------------------------------------------------

## 8. Why SQuAD v2?

SQuAD v2 is suitable for this project because it is specifically
designed for Question Answering.

It provides:

-   Real-world textual contexts
-   Natural-language questions
-   Answer spans
-   Unanswerable questions
-   A standard benchmark for extractive Question Answering

It also works directly with Transformer models fine-tuned for SQuAD.

------------------------------------------------------------------------

## 9. Model

### Model Name

``` text
deepset/roberta-base-squad2
```

### Model Type

RoBERTa-based extractive Question Answering model.

### Role in the Project

The Transformer receives:

``` text
Question + Retrieved Context
```

and predicts:

``` text
Start Position
+
End Position
```

These positions identify the answer span within the retrieved context.

------------------------------------------------------------------------

## 10. Information Retrieval Method

The project uses TF-IDF.

### TF-IDF

TF-IDF stands for:

**Term Frequency - Inverse Document Frequency**

It represents textual information numerically based on how important
words are within a document collection.

The project creates searchable text using:

``` text
question + title + context
```

This text is converted into TF-IDF vectors.

------------------------------------------------------------------------

### Cosine Similarity

Cosine similarity measures how similar two vectors are.

The user question is converted into a TF-IDF vector and compared with
the indexed records.

Conceptually:

``` text
Similarity =
    Question Vector
          compared with
    Knowledge Base Vectors
```

The record with the highest similarity is selected as the retrieved
context.

------------------------------------------------------------------------

## 11. Information Extraction Process

After retrieval, the selected context is sent to the RoBERTa SQuAD2
model.

### Input

``` text
Question:
What was the name of Beyoncé's first solo album?

Context:
Beyoncé Giselle Knowles-Carter...
```

### Model Processing

The model predicts:

``` text
Start Token
End Token
```

The corresponding character positions are obtained from the tokenizer.

### Output

``` text
Answer:
Dangerously in Love
```

------------------------------------------------------------------------

## 12. System Architecture

``` text
                    ┌──────────────────────┐
                    │        User          │
                    │   Natural Question   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Streamlit UI       │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ TF-IDF Vectorizer    │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Cosine Similarity    │
                    │ Retrieval Engine     │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ SQuAD v2 Knowledge   │
                    │ Base                 │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Relevant Context     │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ RoBERTa SQuAD2       │
                    │ Transformer          │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Answer Extraction    │
                    └──────────┬───────────┘
                               │
                  ┌────────────┼────────────┐
                  ▼            ▼            ▼
              Answer       Confidence    Context
```

------------------------------------------------------------------------

## 13. Project Folder Structure

The final project intentionally uses a simple structure.

``` text
question-answering-bot/
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

### `app.py`

Contains the complete application:

-   UI
-   Dataset loading
-   Retrieval index
-   TF-IDF
-   Cosine similarity
-   Hugging Face model
-   Answer extraction
-   Result display

### `requirements.txt`

Contains all Python dependencies.

### `README.md`

Contains project documentation and setup instructions.

------------------------------------------------------------------------

## 14. Installation

### Step 1: Clone or create the project

``` bash
mkdir question-answering-bot
cd question-answering-bot
```

------------------------------------------------------------------------

### Step 2: Create a virtual environment

Windows:

``` powershell
python -m venv venv
```

------------------------------------------------------------------------

### Step 3: Activate the environment

``` powershell
.\venv\Scripts\Activate.ps1
```

The terminal should show:

``` text
(venv)
```

------------------------------------------------------------------------

### Step 4: Install dependencies

``` powershell
python -m pip install -r requirements.txt
```

------------------------------------------------------------------------

## 15. Verify Hugging Face Installation

Before starting the application, run:

``` powershell
python -c "from transformers import AutoTokenizer, AutoModelForQuestionAnswering; print('Hugging Face OK')"
```

Expected:

``` text
Hugging Face OK
```

You can also verify PyTorch:

``` powershell
python -c "import torch; print(torch.__version__)"
```

------------------------------------------------------------------------

## 16. Run the Application

Use:

``` powershell
python -m streamlit run app.py
```

Streamlit normally opens:

``` text
http://localhost:8501
```

If it does not open automatically, copy the Local URL shown in the
terminal into your browser.

------------------------------------------------------------------------

## 17. First Run

During the first run, the application downloads the SQuAD v2 dataset.

The Transformer model is also downloaded:

``` text
deepset/roberta-base-squad2
```

The first run can take longer because the dataset and model must be
cached.

Later runs are faster because Streamlit and Hugging Face cache the
resources.

------------------------------------------------------------------------

## 18. How to Use the Application

### Step 1

Open the application:

``` text
http://localhost:8501
```

### Step 2

Enter a question.

Example:

``` text
What was the name of Beyoncé's first solo album?
```

### Step 3

Click:

``` text
Search Knowledge Base
```

### Step 4

The system retrieves relevant information.

### Step 5

RoBERTa extracts the answer.

### Step 6

The interface displays:

-   Extracted answer
-   Answer confidence
-   Retrieval similarity
-   Retrieved record
-   Topic
-   Matched dataset question
-   Retrieved context
-   Top retrieved records

------------------------------------------------------------------------

## 19. Example

### Question

``` text
What was the name of Beyoncé's first solo album?
```

### Processing

``` text
Question
   ↓
TF-IDF
   ↓
Cosine Similarity
   ↓
Relevant SQuAD Record
   ↓
Retrieved Context
   ↓
RoBERTa SQuAD2
   ↓
Answer
```

### Expected type of output

``` text
Extracted Answer

Dangerously in Love
```

The exact output depends on the retrieved SQuAD context and model
prediction.

------------------------------------------------------------------------

## 20. Why Information Retrieval is Used

A Transformer Question Answering model should not be given the entire
knowledge base at once.

The SQuAD dataset contains thousands of records.

Therefore, the project first narrows the search space using Information
Retrieval.

``` text
Large Knowledge Base
        ↓
TF-IDF Retrieval
        ↓
Top Relevant Records
        ↓
Transformer
```

This improves efficiency and provides a clear IR + NLP architecture.

------------------------------------------------------------------------

## 21. Why TF-IDF?

TF-IDF is used because it is:

-   Simple
-   Fast
-   Easy to understand
-   Easy to implement
-   Suitable for a student-level IR project
-   Interpretable
-   Available through Scikit-learn

It also provides a strong baseline for information retrieval.

------------------------------------------------------------------------

## 22. Why Cosine Similarity?

Cosine similarity is commonly used for comparing text vectors.

It measures the angle between vectors rather than their absolute
magnitude.

A higher similarity indicates that the question and indexed record are
more related.

------------------------------------------------------------------------

## 23. Why RoBERTa?

RoBERTa is a Transformer architecture based on BERT-style contextual
language understanding.

The selected model:

``` text
deepset/roberta-base-squad2
```

is already fine-tuned for extractive Question Answering.

Therefore, the project does not need to train a Transformer from
scratch.

------------------------------------------------------------------------

## 24. Why Hugging Face?

Hugging Face provides:

-   Pre-trained NLP models
-   Tokenizers
-   Datasets
-   Model repositories
-   Easy Python integration

This makes it practical to integrate state-of-the-art NLP models into a
small application.

------------------------------------------------------------------------

## 25. Why Streamlit?

Streamlit was selected because it allows Python-based machine learning
applications to be converted into interactive web applications without
requiring a separate frontend framework.

Advantages:

-   Easy to develop
-   Fast prototyping
-   Python-based
-   Suitable for ML/NLP projects
-   Simple deployment
-   Interactive UI components

------------------------------------------------------------------------

## 26. Advantages

-   Automatic context retrieval
-   No manual document input
-   Uses a real Question Answering dataset
-   Combines traditional IR with Transformer NLP
-   Easy to use
-   Professional web interface
-   Provides source context
-   Provides retrieval and confidence information
-   Uses a pre-trained Transformer
-   Simple architecture

------------------------------------------------------------------------

## 27. Limitations

### 27.1 Knowledge Base Limitation

The system can only answer questions based on information available in
the SQuAD v2 knowledge base.

It is not a general-purpose internet search engine.

------------------------------------------------------------------------

### 27.2 Extractive Answering

The Transformer extracts an answer from the retrieved context.

It does not generate a completely new answer like a generative LLM.

------------------------------------------------------------------------

### 27.3 Retrieval Limitation

TF-IDF is based mainly on lexical similarity.

Questions with different wording but the same meaning may not always
retrieve the best context.

------------------------------------------------------------------------

### 27.4 CPU Performance

Running RoBERTa on CPU can take longer than running it on a GPU.

------------------------------------------------------------------------

### 27.5 Confidence Interpretation

The displayed confidence is an estimated model score and should not be
interpreted as a guaranteed probability of correctness.

------------------------------------------------------------------------

## 28. Future Enhancements

The project can be extended with:

### Semantic Retrieval

Replace or combine TF-IDF with:

-   Sentence Transformers
-   Dense embeddings
-   FAISS
-   ChromaDB

------------------------------------------------------------------------

### Hybrid Retrieval

Combine:

``` text
TF-IDF
+
Semantic Embeddings
```

to improve retrieval quality.

------------------------------------------------------------------------

### Larger Knowledge Bases

The system can be connected to:

-   PDFs
-   Websites
-   Company documents
-   Academic papers
-   College notes
-   Internal databases

------------------------------------------------------------------------

### Document Upload

Future versions can allow:

``` text
PDF → Text Extraction → Chunking → Indexing → QA
```

------------------------------------------------------------------------

### Generative Answering

A future version could combine retrieval with an LLM to produce
natural-language answers.

------------------------------------------------------------------------

### Conversation Memory

The application can be extended to support follow-up questions.

Example:

``` text
User:
Who created the company?

Bot:
John Smith.

User:
When did he create it?

Bot:
The company was created in 1998.
```

------------------------------------------------------------------------

## 29. Evaluation Metrics

The system can be evaluated using:

### Retrieval Metrics

-   Precision@K
-   Recall@K
-   Mean Reciprocal Rank (MRR)
-   Mean Average Precision (MAP)

### Question Answering Metrics

-   Exact Match (EM)
-   F1 Score

### System Metrics

-   Response time
-   Retrieval time
-   Model inference time
-   Memory usage

------------------------------------------------------------------------

## 30. Suggested Evaluation Procedure

For each SQuAD question:

``` text
Question
   ↓
Retrieve top K records
   ↓
Select best context
   ↓
RoBERTa extraction
   ↓
Compare predicted answer
   ↓
Calculate EM / F1
```

This can be added as a separate evaluation module in a future version.

------------------------------------------------------------------------

## 31. Security and Privacy

The current application does not require user accounts or
authentication.

The application uses the publicly available SQuAD v2 dataset.

No private user documents are required for the current version.

For production deployment, authentication, access control, logging, and
secure data handling should be added if private documents are
introduced.

------------------------------------------------------------------------

## 32. Project Workflow

``` text
1. Load SQuAD v2
        ↓
2. Convert validation split into a DataFrame
        ↓
3. Create searchable text
        ↓
4. Build TF-IDF matrix
        ↓
5. Receive user question
        ↓
6. Convert question into TF-IDF vector
        ↓
7. Calculate cosine similarity
        ↓
8. Retrieve best context
        ↓
9. Load RoBERTa SQuAD2
        ↓
10. Tokenize question + context
        ↓
11. Predict start/end positions
        ↓
12. Convert token positions to text
        ↓
13. Display answer
        ↓
14. Display confidence and source
```

------------------------------------------------------------------------

## 33. Main Components

  Component           Function
  ------------------- ---------------------------------
  Streamlit           Web application
  SQuAD v2            Backend knowledge base
  TF-IDF              Text vectorization
  Cosine Similarity   Information retrieval
  RoBERTa             Question understanding
  PyTorch             Transformer execution
  Tokenizer           Converts text into model tokens
  Pandas              Dataset handling
  NumPy               Numerical processing

------------------------------------------------------------------------

## 34. Project Classification

This project belongs to the following areas:

``` text
Natural Language Processing
        +
Information Retrieval
        +
Information Extraction
        +
Question Answering
        +
Transformer Models
        +
Machine Learning Web Application
```

------------------------------------------------------------------------

## 35. Viva Explanation

A short explanation for a presentation or viva:

> "Our project is an Information Retrieval based Question Answering and
> Information Extraction system. We use the SQuAD v2 dataset as the
> backend knowledge base. When a user enters a question, TF-IDF and
> cosine similarity retrieve the most relevant question-context record.
> The retrieved context and user question are then passed to a RoBERTa
> model fine-tuned on SQuAD 2.0. The Transformer predicts the start and
> end positions of the answer in the context. Finally, the system
> displays the extracted answer, confidence score, retrieval similarity,
> and source context through a Streamlit interface."

------------------------------------------------------------------------

## 36. Conclusion

The project demonstrates how traditional Information Retrieval
techniques and modern Transformer-based NLP can be combined to create an
effective Question Answering system.

TF-IDF provides the retrieval layer, while RoBERTa provides the
information extraction layer.

The resulting architecture is simple, explainable, and suitable for
demonstrating the practical integration of Information Retrieval and
Hugging Face Transformer technology.

------------------------------------------------------------------------

## 37. Author

**Project:** IR-Based Question Answering & Information Extraction System

**Technologies:** Python, Streamlit, Scikit-learn, Hugging Face
Transformers, PyTorch, SQuAD v2

**Domain:** Natural Language Processing / Information Retrieval /
Information Extraction
