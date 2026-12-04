# Smart Email Analyzer

A simple multi-agent email analyzer built with **Python**, **LangGraph**, **Streamlit**, and local **Hugging Face** models. It classifies an email, assigns a priority, and suggests a reply.

## What it does

- **Classification Agent** (`agents.py`): predicts a category (`Work`, `Personal`, `Promotion`, `Spam`, `Academic`, `Other`) using `typeform/distilbert-base-uncased-mnli`, with a keyword fallback.
- **Priority Agent** (`agents.py`): assigns `High`, `Medium`, or `Low` priority using rule-based keyword matching.
- **Response Agent** (`agents.py`): generates a short professional reply using `google/flan-t5-base`, with a template fallback.

Agents share one state and run in sequence via LangGraph (`workflow.py`):

```text
Email -> Classification Agent -> Priority Agent -> Response Agent -> Result
```

## Project files

```text
app.py            # Streamlit UI
agents.py         # Agent logic (classification, priority, response)
workflow.py       # LangGraph state and workflow
requirements.txt  # Dependencies
README.md
```

## Setup

Python 3.9+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## Notes

- No API keys or paid services required.
- On the first run, models are downloaded (~1 GB total) and cached locally; after that the app can run offline.
- If a model cannot be loaded, the app falls back to keyword/template logic instead of crashing.
