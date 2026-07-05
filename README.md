# Multi-Agent Research Assistant

AI system that orchestrates Search, Summarizer, and Critic agents to research 
any topic and produce a full cited report — with human approval step.

## How to run

1. Clone the repo
2. Create venv and install: `pip install -r requirements.txt`
3. Add your API keys to `.env`
4. Run: `uvicorn api.main:app --reload --port 8000`
5. Open: `http://localhost:8000/app`

## Tech Stack

| Layer | Tool |
|-------|------|
| Agent framework | LangGraph |
| LLM | Groq llama-3.3-70b |
| Web search | Tavily API |
| Backend | FastAPI |
| Frontend | HTML/CSS/JS |

## Architecture

User Query → Search Agent → Summarizer Agent → Critic Agent → Human Approval → Final Report