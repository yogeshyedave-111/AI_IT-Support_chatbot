# 🤖 AI IT Support Chatbot

An AI-powered IT Support Chatbot designed to assist users with common IT-related issues through intelligent conversational interactions.

The project uses **Python, LangGraph, and locally running LLMs through Ollama** to build an AI-based IT support assistant.

## 🚀 Project Overview

Traditional IT support often requires users to wait for technical assistance to resolve common problems.

This project aims to simplify IT support by developing an intelligent chatbot that can understand user queries and provide relevant troubleshooting guidance.

The long-term goal is to evolve this chatbot into a more advanced, multilingual and voice-enabled AI IT Support Assistant.

## ✨ Key Features

- **AI-Powered Conversations:** Understands and responds to IT-related user queries.
- **LangGraph Integration:** Uses graph-based workflows for structured AI interactions.
- **Local LLM Integration:** Runs language models locally using Ollama.
- **IT Troubleshooting:** Designed to assist with Windows, Linux, networking, databases, cloud, programming and DevOps-related issues.
- **Conversation History:** Maintains conversational context.
- **Voice Recognition (Experimental):** Exploring voice-based interaction using speech recognition.
- **Multilingual Support (Planned):** Future support for English, Hindi and Marathi.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangGraph | AI workflow orchestration |
| LangChain | LLM integration |
| Ollama | Local LLM execution |
| Llama 3.2 (3B) | Language model |
| Faster-Whisper / Whisper | Voice recognition experiments |
| Git & GitHub | Version control |

## 📂 Project Structure

```text
AI_IT-Support_chatbot/
│
├── app.py
├── config.py
├── first_graph.py
├── openai_graph.py
├── test_setup.py
├── voice_diagnostic.py
├── voice_test.py
│
├── .gitignore
└── README.md
```

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/yogeshyedave-111/AI_IT-Support_chatbot.git
```

### 2. Navigate to the Project

```bash
cd AI_IT-Support_chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install Dependencies

Install the required packages according to your project configuration.

Core packages include:

```bash
pip install langgraph langchain langchain-ollama python-dotenv
```

### 5. Install and Start Ollama

Download Ollama:

https://ollama.com/

Pull the language model:

```bash
ollama pull llama3.2:3b
```

Make sure Ollama is running locally.

### 6. Run the Application

```bash
python app.py
```

## 🧠 Project Development Roadmap

The project is being developed incrementally with the following goals:

- [x] Initial Python environment setup
- [x] Basic LangGraph workflow
- [x] Local LLM integration using Ollama
- [x] Conversational IT support assistant
- [x] Multilingual speech recognition experiments
- [ ] Retrieval-Augmented Generation (RAG) integration
- [ ] Knowledge-base-driven IT troubleshooting
- [ ] Voice-based chatbot interaction
- [ ] English, Hindi and Marathi language support
- [ ] Advanced agentic AI capabilities
- [ ] Production-ready deployment

## 🎯 Vision

The vision is to transform a traditional IT support chatbot into an intelligent **Agentic AI IT Support Assistant** capable of understanding technical problems, retrieving relevant knowledge, guiding users through troubleshooting steps and eventually automating selected IT support workflows.

## 👨‍💻 Author

**Yogesh Yedave**

GitHub: https://github.com/yogeshyedave-111

---

⭐ If you find this project interesting, consider giving it a star!

*This project is actively evolving as part of my journey in AI Engineering, LangGraph and Agentic AI development.*
