# <div style="text-align: center;"> My Portfolio </div>

## **1. Introduction:**
I am a software developer, based out of Bangalore, India, with more than 15 years of experience in designing and developing software features and products that meet or exceed customer expectations.


I am currently developing AI/ML solutions to help customers with their business requirements, with a key focus on Large Language Models(LLMs), agentic AI development, deep learning, natural language processing (NLP), computer vision, and linear and logistic regression.

More details regarding my work portfolio are available at my GIT repository: https://github.com/AdithyaKR001/My_portfolio

I hold a post-graduate Master of Science (M.Sc.) degree in Machine Learning and Artificial Intelligence (ML and AI) from Liverpool John Moores University (LJMU), United Kingdom and a graduate engineering degree, B.E. in Computer Science and Engineering, from Anna University, Chennai, India.

My key skills include:
* Python
* Natural Language Processing.
* Deep Learning.
* Agentic AI.
* Large Language Models(LLMs).
* Linear Regression.
* Logistic Regression.
* Full-stack development.
* Java.
* Node.js

## **2. My projects:**

### **a. Large Language Models(LLMs) & Agentic AI Projects:**

> **About projects i–iii (reference builds):** these three are open, runnable reference implementations of patterns I have applied in client and SAP work: a tool-using DevOps agent, retrieval over a knowledge base of resolved incidents, and production concerns around embedding inference. Client code and data can't be shared, so each one is rebuilt from scratch on **synthetic or mock data** and can be run end to end on a laptop. They are not client deliverables, and no client names, code or data appear in them.

| Project | Pattern it demonstrates | Where I have used the pattern | Data |
|---|---|---|---|
| [i. Agentic DevOps Copilot](./2.a.i.%20Agentic%20DevOps%20Copilot) | Tool-using LLM agent with a human approval gate on write actions | LLM-based DevOps assistant work at SAP (Joule-style agent) | Mock JSON (pipelines, logs, tickets, usage) |
| [ii. Incident-RAG](./2.a.ii.%20Incident-RAG) | Grounded RAG with citations and a retrieval evaluation harness | Incident-similarity retrieval over resolved tickets (see v. SmartResolve) | Synthetic: 184 incidents, 10 runbooks, 44 golden Q&A |
| [iii. Model Serving at Scale (mini)](./2.a.iii.%20Model%20Serving%20at%20Scale) | Batched, cached, observable, autoscaled embedding service | Large-scale vectorization of incident data for retrieval | Synthetic request text, mock embedding backend |

#### **i.	Agentic DevOps / Engineering Copilot (reference build):**

* A tool-using LLM agent that helps engineers track CI/CD pipelines, diagnose build/test failures, inspect resource usage, and manage tickets. It is a reference build of the agent pattern I have worked with on enterprise DevOps assistants at SAP (Joule-style): an LLM that plans, calls tools, and asks a human before it changes anything. It runs fully locally against mock DevOps data, so no real CI/CD or ticketing credentials are needed to try it.

* Programming language used: Python.

* Python libraries used:
    * LangGraph
    * LangChain
    * langchain-ollama / langchain-openai
    * FastAPI
    * Streamlit
    * python-dotenv

* Other technologies used:
    * Ollama: local LLM serving (tool-capable models such as Llama 3.1, Qwen 2.5, Mistral-Nemo), with OpenAI as a swappable alternative.
    * Docker & Docker Compose: one-command run of the full stack (API, Streamlit UI, Ollama).
    * GitHub Actions: workflow definition for the deterministic test/eval suite (included in the project folder).

* Architecture:
    * Agentic design: a LangGraph ReAct planning + tool-routing loop (not a single prompt), exposed via a CLI, a FastAPI REST API, and a Streamlit chat UI.
    * Tool use / function calling over a realistic DevOps toolset: `list_pipelines`, `get_pipeline_status`, `get_build_logs`, `get_resource_usage`, `list_tickets`, `count_tickets`, `create_ticket`.
    * Human-in-the-loop (HITL) approval gate on the write action (`create_ticket`) — the agent must get explicit approval before changing anything.
    * Clean separation of agent / tools / data, so tools can be swapped from mock JSON to real CI/CD, ITSM, and metrics APIs without touching the agent.

* Datasets used:
    * Mock DevOps data in local JSON: CI/CD pipelines with stages, statuses and commits; build/test logs; CPU/memory/build-minutes/cost per pipeline; engineering tickets.

* Processing / evaluation steps:
    * Automated, repeatable agent evaluation (not manual eyeballing), scoring four dimensions: tool correctness, answer correctness, no invented ids (grounding/faithfulness), and respected HITL (safety) — with latency and tool-sequence also recorded.
    * Deterministic scorer/harness unit tests (no API key or model required), plus a harness that runs the live agent against a labelled set of 6 cases and gates on a pass-rate threshold. The live run needs an LLM (Ollama or an OpenAI key); a checked-in report of that run is still to come.

#### **ii.	Incident-RAG: Grounded incident-resolution assistant (reference build):**

* A production-style RAG (Retrieval-Augmented Generation) service over a DevOps knowledge base of resolved incidents and runbooks. Given a failure question in natural language, it retrieves the most relevant documents, answers only from that context, and cites the document ids it used. It is a reference build of the incident-retrieval pattern behind SmartResolve (project v), extended with grounded answer generation, citations and a measurable evaluation loop. It pairs with the Agentic DevOps Copilot above as the retrieval layer that agent would call. Runs fully locally on Ollama, no API key required.

* Programming language used: Python.

* Python libraries used:
    * LangChain / LangChain-core / LangChain-text-splitters
    * langchain-ollama / langchain-openai
    * langchain-chroma / ChromaDB
    * FastAPI
    * Streamlit
    * Pandas

* Other technologies used:
    * Ollama: local chat (Llama 3.1) and embedding (nomic-embed-text) models.
    * Chroma: vector store for the embedded document corpus.
    * Docker & Docker Compose: one-command run of the full stack (ingest, API, chat UI, dashboard, Ollama).
    * GitHub Actions: workflow definition for the deterministic test/eval suite (included in the project folder).

* Architecture:
    * End-to-end RAG pipeline: ingest → chunk → embed → vector store (Chroma) → retrieve top-k → optional lexical rerank → grounded generation with citations.
    * Interfaces: a CLI, a FastAPI REST API (`POST /query`), and a Streamlit chat UI showing citations and retrieved context.
    * A separate Streamlit metrics dashboard visualizes evaluation results.
    * Fully env-driven tuning (`TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RERANK`) for a measure-tune-remeasure workflow.

* Datasets used:
    * Synthetic, reproducible corpus generated by a data-generation script (no real incident data): 184 resolved incidents (symptoms, root cause, resolution) across 10 failure categories and 10 services, one runbook per category, plus 44 labelled golden Q&A pairs for evaluation.

* Processing / evaluation steps:
    * A RAG-specific evaluation harness (deterministic, unit-tested) scoring hit-rate@k, recall@k, precision@k, MRR, answer key-fact coverage, and citation validity.
    * Gated evaluation: the eval exits non-zero when hit-rate@k falls below a threshold, so a CI job can block retrieval/quality regressions. The metric unit tests run without a model; the full retrieval + generation eval needs Ollama.

#### **iii.	Model Serving at Scale (mini) (reference build):**

* A reference build of the serving concerns that come up once embedding pipelines like the one in SmartResolve (project v) move to production: throughput, latency, cost per request and observability. A focused demonstration of scalable, observable model inference: a FastAPI embedding service with server-side request batching, an LRU+TTL cache, Prometheus metrics, a Grafana dashboard, and a Kubernetes HorizontalPodAutoscaler, backed by a load test that measures the effect of batching and caching rather than just claiming it. Runs fully locally with a dependency-free mock backend (no model download, no API key), and is pluggable to a real local Ollama embedding model with one env var.

* Programming language used: Python.

* Python libraries used:
    * FastAPI
    * Pydantic / pydantic-settings
    * prometheus-client
    * cachetools
    * NumPy
    * httpx

* Other technologies used:
    * Docker & Docker Compose: one-command stack (app + Prometheus + Grafana), with DNS-based service discovery so scaling replicas locally (`--scale`) is picked up automatically by both routing and metrics scraping.
    * Prometheus: request rate, cache hit ratio, batch size, backend latency, and queue depth.
    * Grafana: auto-provisioned dashboard visualizing all of the above.
    * Kubernetes: Deployment + HorizontalPodAutoscaler (CPU-based) manifests for the production autoscaling path.

* Architecture:
    * Dynamic server-side batching: concurrent single-item embed requests are coalesced into one backend call (bounded by a max batch size and a max wait time), amortizing per-call model overhead.
    * LRU+TTL cache in front of the batcher, so a repeated query skips inference entirely.
    * A pluggable embedding backend: a deterministic, dependency-free mock by default, or a real Ollama model (`nomic-embed-text`) behind one environment variable — the same embedding call Incident-RAG's ingestion pipeline makes, now batched, cached, metered, and horizontally scalable.

* Datasets used:
    * Synthetic request text generated at load-test time (no external dataset needed) to exercise realistic repeat/cache-hit patterns.

* Processing / evaluation steps:
    * A before/after load test comparing three server configurations (no batching or caching, batching only, batching plus caching) under identical concurrent traffic, reporting throughput and p50/p95/p99 latency for each — checked-in result shows roughly a 9x throughput improvement from naive to fully-optimized.
    * The load test runs against the mock backend on one machine, so the numbers show the relative effect of batching and caching (about 66 → 127 → 580 requests/second), not production capacity.
    * Deterministic unit tests (cache eviction/TTL, mock backend, and batch-coalescing behaviour) requiring no model or network access, with a GitHub Actions workflow definition included in the project folder.

#### **iv.	AI Medical Summary Generation using LLMs for client in the medical insurance domain:**

* Development of an application to generate AI-based LLM medical summaries to calculate the life expectancy of patients, using large-language models, to speed up medical insurance calculation by 70% and find candidates for potential insurance arbitration by 60%.

* Programming languages used: Python and Node.js.

* Python libraries used:
    * OlmOCR
    * AWS Textract
    * OpenAI
    * Flask
    * Puppeteer
* Other technologies used:
    * DigitalOcean: cloud computing platform to host the microservices for the various functionalities of the application.
    * Firebase: to store the input and output files and to log the generated summary and runtime errors in RTDB.
    * Large Language Models used:
       * ChatGPT 5.0 Mini.
       * Gemini 2.5 Flash.
       * Grok 3.0. 

* Datasets used:
    * Historical medical records of customers and manually generated medical summaries in PDF format.
    * Expert-calculated age-wise and gender-wise mortality multiplier information in csv format.

* Processing steps:
    * OCR: conversion of input information in PDF format into textual format (.jsonl output).
    * De-identification: removal of personally identifiable information (PII) from the OCRed data (.jsonl output).
    * Summarization: generation of medical summary using the de-identified information (with program-based chunking), pre-built input prompt and expert-created mortality multiplier information (.jsonl output).
    * Report generation: generating an output PDF report in a specific format, for presentation of the AI-based medical summary from the previous step (.pdf output).

#### **v.	SmartResolve: AI-powered RAG Agent for Quick Incident Resolution:**

* Development of a RAG (Retrieval-Augmented Generation) AI-agent to help resolve customer incidents quickly, using the knowledge base of past resolved incidents. For a particular incident, the AI agent will retrieve the top 10 similar incidents, based on the details shared in the current open incident.

* Programming language used: Python.

* Python libraries used:
    * Langchain
    * ChatOpenAI
    * OpenAIEmbeddings
    * HanaDB
    * FastAPI
* Other technologies used:
    * Databricks: for mass data pre-processing and vectorization.
    * Streamlit: front-end chat application (integrated with ServiceNow) leveraging ChatOpenAI library for conversational and visualization capabilities.
    * A cloud foundry application with API endpoints implemented using FASTAPI, integrated with the Streamlit front-end chat application, that provides the results of the incident similarity search.

* Datasets used:
    * Historical data of all the customers incidents resolved till date, obtained via APIs, from ServiceNow.

* Processing steps:
    * Data pre-processing module:redundant feature elimination, feature engineering i.e. creation of incident metadata column and incident details column, with appropriate information labelling.
    * Data Vectorization module: Chunking and storing the vectorized (embeddings) version of the incident information in the HANA vector database.
    * Similarity Search module: Takes input incident information via chat application, looks up the vector database, and returns the top 10 relevant incidents.


### **b. Natural Language Processing:**

#### **i.	Emotion and Personality Trait Detection from social media text:**

* Development of a hybrid deep-learning classification model to address existing research gaps and build a better classifier to determine the personality trait or emotion being conveyed by input lines of text gathered from social media.

* Programming language used: Python.

* Python libraries used: NLTK, Keras, Gensim (FastText, Word2Vec), GloVe, Sklearn etc.

* Datasets used:
    * MBTI
    * TEC
    * ISEAR

* Processing steps:
    * Data pre-processing steps (text cleanup, lemmatization, word tokenization etc).
    * Data splitting (train-validation-test split).
    * Text tokenization.
    * Label encoding.
    * Class imbalance handling.
    * Word embedding (FastText, GloVe,  Word2Vec).
    * CNN layers.
    * Bi-directional LSTM (or) Bi-directional GRU layer.
    * Classification layer (softmax).
    * Model performance evaluation (precision, recall, accuracy, F1 score, AUROC).


#### **ii.	Automatic Ticket Classification for a Banking Solution:**

* Development and evaluation of classifier models, to classify customer complaints based on the products (or) services, by first using NLP techniques such as topic modelling and NMF, to identify the topics (or) classes to segregate the data based on, and then building multiple supervised ML classifiers model using the same, and finally identifying the best performing classifier.
  
* Programming language used: Python.
  
* Python libraries used: Sklearn, Pandas, Wordcloud, Pandas etc.

* Dataset used: dataset of complaints received by banking customers.
  
* Processing steps:
    * Data loading and text pre-processing.
    * Exploratory data analysis (EDA).
    * Feature extraction and topic modelling.
    * Model building (supervised), training and evaluation.
    * Model inference.

#### **iii.	Disease-Treatment Matching for HealthCare application:**

* A classifier model to determine the correct treatment for the input disease symptoms was developed, using the Conditional Random Field (CRF) technique in NLP. The output was a dictionary of the symptoms and their corresponding medical treatment.

* Programming language used: Python.

* Python libraries used: sklearn_crfsuite, spacy etc.

* Processing steps:
    * Data pre-processing. 
    * Concept identification using PoS tagging.
    * Feature extraction, model building and evaluation using CRF.
    * Disease-Treatment dictionary creation.

## **c.	Computer Vision:**

#### **i.	Skin Cancer Detection:**

* Built a deep-learning based classifier to correctly detect the type of skin cancer from an input image.
  
* Programming language: Python.
  
* Python libraries used: tensorflow, keras, numpy, augmentor etc.
  
* Processing steps:
    * Data splitting.
  
    * Handling class imbalance using the augmentor library.
  
    * Improving the training data quality through image rotation, flipping etc.
  
    * Model training and evaluation.

#### **ii.	Gesture Recognition:**

* Developed a machine learning model (deep learning model) to correctly identify the gesture being performed, from an input set of images that represent a video.
  
* Programming language used: Python.
  
* Python libraries used: keras, tensorflow, cv2 etc.

* Processing steps:
    * Data augmentation and splitting.
    * Model training and evaluation.

## **d.	Other projects:**

#### **i.	Customer churn classifier for the Telecom Industry:**

* Built a prediction model for a leading company in the telecom industry to predict churn of high value customers.
  
* Programming language used: Python.
  
* Python libraries used: sklearn, matplotlib etc.
  
* Processing steps:
    * Initial analysis, data visualization and data cleanup.
  
    * Building different models with principal component analysis (PCA): logistic regression, random forest etc.
  
    * Building different models without principal component analysis (PCA): logistic regression, random forest etc.
  
    * Models’ evaluation and selection of the best performing model.
  
    * Important churn factors’ identification.

#### **ii.	Real-estate price prediction and analysis:**

* Development of an ML model to better predict housing sale prices for the real-estate industry and to better identify the key factors affecting the same.
  
* Programming language used: Python.
  
* Python libraries used: sklearn, matplotlib etc.
  
* Model processing steps:
  
    * Data cleanup, visualization, train and test data creation.
  
    * Regression model building using Ridge and Lasso, and evaluation.

#### **iii.	Bike-sharing demand prediction and analysis:**

  * Built a predictive model, to better understand the driving factors behind the demand for shared bikes and enabling the bike sharing provider to formulate a better business strategy to meet the customer’s expectations.
  
  * Programming language used: Python.

  * Python libraries used: sklearn, matplotlib, numpy etc.
    
  * Processing steps:

    * Data pre-processing: visualization, cleanup etc.
    
    * Train-test data creation.
    
    * Linear model building, with recursive feature elimination.
    
    * Model evaluation and further refinement to obtain the best performing model.
  
    * Drawing inferences from the resulting model.




