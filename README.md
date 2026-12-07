

\# StudyMind AI



\### Local AI-Powered Academic Assistant



StudyMind AI is a privacy-focused academic assistant that transforms PDF study materials into interactive conversations, quizzes, and structured revision notes using Retrieval-Augmented Generation (RAG).



The application uses locally hosted language models and hybrid information retrieval to provide document-grounded academic assistance without requiring paid cloud AI APIs.



\## Key Features



\- \*\*Academic AI Chat:\*\* Ask questions based on uploaded study materials.

\- \*\*Multi-PDF Support:\*\* Process and search across multiple PDF documents.

\- \*\*Exam-Oriented Answers:\*\* Generate General, 2-mark, 8-mark, and 16-mark answers.

\- \*\*Hybrid Retrieval:\*\* Combine semantic similarity and keyword matching.

\- \*\*Source Transparency:\*\* Inspect retrieved evidence with document names and page references.

\- \*\*Evidence Evaluation:\*\* Assess the relevance and sufficiency of retrieved information.

\- \*\*Interactive Quizzes:\*\* Generate MCQs with automated scoring and answer explanations.

\- \*\*Revision Notes:\*\* Generate quick revision, detailed notes, and exam preparation material.

\- \*\*Downloadable Notes:\*\* Export revision notes in Markdown format.

\- \*\*Local AI Inference:\*\* Run the language model locally using Ollama.

\- \*\*Modern Dashboard:\*\* Responsive dark-themed Streamlit interface.



\## Technology Stack



| Component | Technology |

|---|---|

| Programming Language | Python |

| Frontend | Streamlit |

| Large Language Model | Qwen2.5 3B |

| Local Inference | Ollama |

| Embedding Model | all-MiniLM-L6-v2 |

| Deep Learning Framework | PyTorch |

| PDF Processing | PyPDF |

| Vector Search | NumPy |

| Retrieval | Hybrid RAG |

| Styling | HTML, CSS, TOML |

| Version Control | Git and GitHub |



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[PDF Documents] --> B\[Text Extraction]

&#x20;   B --> C\[Text Chunking]

&#x20;   C --> D\[Sentence Transformer]

&#x20;   D --> E\[Vector Embeddings]



&#x20;   F\[User Query] --> G\[Hybrid Retrieval]

&#x20;   E --> G



&#x20;   G --> H\[Retrieved Evidence]

&#x20;   H --> I\[Evidence Evaluation]

&#x20;   I --> J\[Local LLM - Qwen2.5]

&#x20;   H --> K\[Quiz Generation]



&#x20;   J --> L\[Academic Answers]

&#x20;   J --> M\[Revision Notes]

&#x20;   K --> N\[Interactive Quiz]



&#x20;   L --> O\[Streamlit Dashboard]

&#x20;   M --> O

&#x20;   N --> O

```



\## How It Works



1\. Upload one or more text-based PDF documents.

2\. Extract text and preserve page references.

3\. Divide extracted text into overlapping chunks.

4\. Generate 384-dimensional normalized embeddings.

5\. Convert the user query into a vector representation.

6\. Retrieve relevant chunks using semantic and keyword matching.

7\. Supply retrieved evidence to the local language model.

8\. Display academic answers, quizzes, or revision notes.



\## Retrieval Strategy



StudyMind AI uses a weighted hybrid retrieval approach:



Hybrid Score = 0.7 × Semantic Score + 0.3 × Keyword Score



The retrieval pipeline combines:



\- Cosine similarity using normalized embeddings

\- Keyword matching

\- Relevance filtering

\- Duplicate chunk removal

\- Document and page-level source tracking



This approach improves exact keyword matching while retaining semantic search capabilities.



\## Application Modes



\### 1. Academic Chat



\- Document-grounded question answering

\- Exam-oriented answer formats

\- Follow-up question handling

\- Expandable retrieved evidence

\- Conversation history within the active session



\### 2. Smart Quiz



\- Topic-based MCQ generation

\- Configurable question count

\- Question structure validation

\- Automated scoring

\- Percentage-based performance feedback

\- Correct answer explanations



\### 3. Revision Notes



\- Quick Revision

\- Detailed Notes

\- Exam Preparation

\- Retrieved source references

\- Downloadable Markdown reports



\## Installation and Setup



\### Prerequisites



\- Python 3.10 or compatible version

\- Git

\- Ollama

\- Internet connection for initial dependency and model downloads



\### Step 1: Clone the Repository



```bash

git clone https://github.com/Shruti-K-A/StudyMindAI.git

cd StudyMindAI

```



\### Step 2: Create a Virtual Environment



```cmd

python -m venv venv

venv\\Scripts\\activate

```



\### Step 3: Install Dependencies



For CPU-only PyTorch:



```bash

pip install torch --index-url https://download.pytorch.org/whl/cpu

```



Install the remaining dependencies:



```bash

pip install -r requirements.txt

```



\### Step 4: Install Ollama



Download Ollama from:



https://ollama.com/download



Download the language model:



```bash

ollama pull qwen2.5:3b

```



Ensure Ollama is running before launching the application.



\### Step 5: Download the Embedding Model



```bash

python -c "from sentence\_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2', device='cpu')"

```



\### Step 6: Launch StudyMind AI



```bash

python -m streamlit run app.py

```



Open the application at:



http://127.0.0.1:8501



\## Core Project Structure



```text

StudyMindAI/

|

|-- .streamlit/

|   |-- config.toml

|

|-- src/

|   |-- document\_processor.py

|   |-- embedding\_engine.py

|   |-- retrieval\_engine.py

|   |-- answer\_engine.py

|   |-- quiz\_engine.py

|   |-- quiz\_ui.py

|   |-- revision\_engine.py

|   |-- revision\_ui.py

|

|-- app.py

|-- requirements.txt

|-- .gitignore

|-- README.md

```



\## Privacy and Local Processing



StudyMind AI is designed to process uploaded documents and generate responses locally.



\- No paid cloud AI API required.

\- Local language model inference.

\- Local embedding generation.

\- Streamlit usage statistics disabled.

\- Application server restricted to localhost.

\- Offline operation supported after initial model and dependency downloads.



Private study materials and model weights are excluded from the repository.



\## Limitations



\- CPU-based inference may result in longer response times.

\- Scanned or image-only PDFs require OCR, which is not currently supported.

\- AI-generated answers may contain inaccuracies.

\- Evidence evaluation may occasionally reject relevant information.

\- Retrieved source references do not guarantee factual correctness.

\- Complex diagrams and mathematical expressions may not be extracted accurately.

\- Conversation history and indexed documents are session-based.

\- Multiple distinct PDF documents require further testing.



Users should verify important academic information against the original documents.



\## Future Enhancements



\- OCR support for scanned documents

\- Persistent vector database

\- PDF-based revision note exports

\- Improved citation validation

\- Document-level search filters

\- Streaming AI responses

\- Retrieval accuracy benchmarking

\- Advanced learning analytics



\## Learning Outcomes



This project demonstrates practical experience in:



\- Retrieval-Augmented Generation

\- Large Language Model integration

\- Natural Language Processing

\- Vector embeddings and similarity search

\- Hybrid information retrieval

\- Prompt engineering

\- Document processing

\- Python application development

\- Streamlit frontend development

\- Local AI deployment

\- Modular software architecture



\## Developer



\*\*Shruti K A\*\*



Electronics and Communication Engineering



GitHub: https://github.com/Shruti-K-A



\---



StudyMind AI — Learn smarter. Revise better.



