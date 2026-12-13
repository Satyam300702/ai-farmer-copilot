\# 🌱 AI Farmer Copilot



An AI-powered agricultural assistant designed to help farmers understand crop diseases, receive crop-specific guidance, and access weather-aware agricultural information.



The system combines Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), computer vision, and agentic workflows to provide context-aware agricultural assistance.



\## ✨ Key Features



\- \*\*AI Agricultural Assistant:\*\* Answers agriculture-related questions using an LLM.

\- \*\*Crop Disease Detection:\*\* Uses a ResNet50 deep learning model to identify plant diseases from uploaded images.

\- \*\*Retrieval-Augmented Generation (RAG):\*\* Retrieves relevant information from an agricultural knowledge base.

\- \*\*Agentic AI Workflow:\*\* Uses LangGraph to coordinate query analysis, routing, retrieval, vision, and response generation.

\- \*\*Weather Integration:\*\* Retrieves weather information through the Open-Meteo API.

\- \*\*Conversation Persistence:\*\* Uses PostgreSQL and LangGraph checkpointing to maintain conversation history.

\- \*\*Input Guardrails:\*\* Includes input validation and safety checks.

\- \*\*Evaluation Framework:\*\* Includes DeepEval and regression evaluation scripts.



\## 🏗️ System Architecture



```text

&#x20;                User

&#x20;                  |

&#x20;                  v

&#x20;            Streamlit UI

&#x20;                  |

&#x20;                  v

&#x20;             FastAPI Backend

&#x20;                  |

&#x20;                  v

&#x20;            LangGraph Workflow

&#x20;                  |

&#x20;         +--------+--------+

&#x20;         |        |        |

&#x20;         v        v        v

&#x20;      Query     RAG      Vision

&#x20;     Analysis  Retrieval  Model

&#x20;         |        |        |

&#x20;         +--------+--------+

&#x20;                  |

&#x20;                  v

&#x20;           Weather Integration

&#x20;                  |

&#x20;                  v

&#x20;            LLM Response

&#x20;                  |

&#x20;                  v

&#x20;             User Response



&#x20;      PostgreSQL: Conversation Checkpoints

&#x20;      ChromaDB: Vector Knowledge Store

```



\## 🛠️ Technology Stack



| Component | Technology |

|---|---|

| Frontend | Streamlit |

| Backend | FastAPI |

| AI Workflow | LangGraph |

| LLM Integration | Groq |

| RAG Framework | LangChain |

| Vector Database | ChromaDB |

| Embeddings | Sentence Transformers |

| Computer Vision | TensorFlow, ResNet50 |

| Image Processing | OpenCV |

| Database | PostgreSQL |

| Weather API | Open-Meteo |

| Evaluation | DeepEval, Regression Testing |



\## 📁 Project Structure



```text

AI-Farmer-Copilot/

│

├── agent/

│   ├── answer\_node.py

│   ├── chatbot.py

│   ├── context\_fusion.py

│   ├── graph.py

│   ├── input\_guardrails.py

│   ├── query\_analyzer.py

│   ├── rag\_node.py

│   ├── router.py

│   ├── state.py

│   ├── vision\_node.py

│   └── weather\_tool.py

│

├── rag/

│   ├── config.py

│   ├── document\_loader.py

│   ├── embedding.py

│   ├── llm.py

│   ├── prompt.py

│   ├── rag\_pipeline.py

│   ├── retrive.py

│   ├── text\_splitter.py

│   └── vectorstore.py

│

├── vision/

│   ├── class\_names.json

│   ├── disease\_query.py

│   └── predict.py

│

├── deep\_eval/

├── regression/

├── backend.py

├── streamlitapp.py

├── config.py

├── disease\_prompt.py

├── image\_pipeline.py

├── crop\_full\_knowledge\_base\_v3.json

├── docker-compose.yaml

├── requirements.txt

├── requirements-dev.txt

└── .env.example

```



\## ⚙️ Installation and Setup



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd AI-Farmer-Copilot

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

python -m pip install -r requirements.txt

```



Development and evaluation dependencies:



```bash

python -m pip install -r requirements-dev.txt

```



\### 4. Configure environment variables



Create a `.env` file using `.env.example` as a template.



Configure the required values:



```env

GROQ\_API\_KEY=your\_groq\_api\_key



POSTGRES\_URI=your\_postgresql\_connection\_string

DATABASE\_URL=your\_postgresql\_connection\_string



API\_BASE\_URL=http://127.0.0.1:8000

```



Add any optional API keys required by your configuration.



\*\*Never upload your actual `.env` file or API credentials to GitHub.\*\*



\### 5. Start PostgreSQL



Configure `POSTGRES\_PASSWORD` in your local `.env` file, then run:



```bash

docker compose up -d

```



\### 6. Run the application



Open two separate terminals.



\*\*Terminal 1 — Backend\*\*



```bash

uvicorn backend:app --reload

```



\*\*Terminal 2 — Frontend\*\*



```bash

streamlit run streamlitapp.py

```



Open the local Streamlit URL displayed in the terminal.



\## 🧪 Evaluation and Testing



The project includes evaluation and regression-testing scripts.



\- DeepEval-based response evaluation

\- Retrieval evaluation

\- Context relevance and faithfulness evaluation

\- Safety and toxicity evaluation

\- Latency comparison

\- Tool correctness evaluation



Refer to the `deep\_eval/` and `regression/` directories for the evaluation scripts and datasets.



\## 📦 Model Hosting



The ResNet50 model file is intentionally excluded from Git because of its large size.



Before deploying the application to a cloud environment, host the model separately (for example, on Hugging Face Hub) and configure the application to download or load it from the hosted location.



\## 🔐 Security



\- API credentials are managed through environment variables.

\- Local databases, generated caches, and model artifacts are excluded from Git.

\- Input guardrails are included in the AI workflow.



For public deployment, configure authentication, rate limiting, and production CORS settings.



\## 🚀 Future Improvements



\- Multilingual agricultural assistance

\- Improved disease classification accuracy

\- Expanded agricultural knowledge base

\- Better retrieval and response evaluation

\- Production-ready cloud deployment

\- Farmer feedback and recommendation improvements



\## 👨‍💻 Author 



Developed as an AI/ML project focused on applying Agentic AI, RAG, and Computer Vision to real-world agricultural problems.



