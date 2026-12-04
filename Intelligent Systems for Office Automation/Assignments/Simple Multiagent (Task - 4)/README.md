# Smart Email Analyzer

A multi-agent email analyzer built with **Python**, **LangGraph**, **Streamlit**,
and **local Hugging Face models**. It classifies an email, assigns a priority,
and suggests a professional reply.

No API keys, cloud services, or paid APIs are required. The models download once
on the first run and then work offline.

## Overview

The app uses three agents that share one state dictionary:

1. **Email Classification Agent**
   - Uses the zero-shot classification model
     `typeform/distilbert-base-uncased-mnli`.
   - Categories: Work, Personal, Promotion, Spam, Academic, Other.
   - Writes `category`, `confidence`, and `classification_reason`.
   - Extracts related keywords to explain the prediction.
   - Falls back to keyword-based classification if the model cannot load or run.

2. **Email Priority Agent**
   - Pure rule-based logic, no model.
   - High: `urgent`, `immediately`, `asap`, `deadline`, `today`, `tomorrow`,
     `final notice`, `overdue`.
   - Medium: `soon`, `this week`, `reminder`, `follow up`, `please review`.
   - Low: everything else.
   - Writes `priority` and `priority_reason`.

3. **Email Response Suggestion Agent**
   - Uses `google/flan-t5-base` to generate a short, polite, professional reply.
   - Falls back to category-based templates if the model fails or returns text
     that is empty or shorter than 15 characters.
   - Writes `suggested_reply` and `reply_source`
     (`Hugging Face model` or `Template fallback`).

## Architecture

```text
Email Input
    |
    v
Classification Agent  (Hugging Face zero-shot model / keyword fallback)
    |
    v
Priority Agent        (keyword and rule-based)
    |
    v
Response Agent        (Hugging Face text2text model / template fallback)
    |
    v
Final Report
```

The agents share this state:

```text
email, category, confidence, classification_reason,
priority, priority_reason, suggested_reply, reply_source
```

## Project Structure

```text
smart_email_analyzer/
├── app.py            # Streamlit user interface
├── agents.py         # Classification, priority, and response agents
├── workflow.py       # TypedDict state and LangGraph workflow
├── requirements.txt  # Python dependencies
└── README.md         # This documentation
```

## Installation

Python 3.9 or newer is recommended. A virtual environment is optional but
suggested.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Then open the URL shown in the terminal, usually
[http://localhost:8501](http://localhost:8501).

## Usage

1. Paste an email into the text area.
2. Click **Analyze Email**.
3. Review the category with confidence, the color-coded priority badge, the
   reasons, and the suggested reply.
4. Copy the suggested reply from the text box.
5. Click **Clear** to reset the input and results.

The first analysis loads the models and may take a while. Later analyses reuse
the cached models and run offline.

## Example

Input:

```text
Dear Student, Your project submission deadline is tomorrow.
Please submit your final report immediately.
```

Output:

- **Category:** Academic (~87% confidence when using the model)
- **Priority:** High
- **Classification Reason:** Model predicted 'Academic' (87% confidence).
  Related terms found: 'student', 'project', 'submission', 'report', and
  'deadline'.
- **Priority Reason:** The email contains urgent terms such as 'immediately',
  'deadline', and 'tomorrow'.
- **Suggested Reply:** A professional reply acknowledging the deadline and
  confirming that the report will be submitted promptly.
- **Reply Source:** Hugging Face model (or Template fallback when offline/if the
  model is unavailable)

## Models and Offline Use

The first run downloads two models from Hugging Face:

- `typeform/distilbert-base-uncased-mnli` (zero-shot classification)
- `google/flan-t5-base` (text generation)

Together they are roughly **1 GB**, depending on the platform and cache format.
After the first download they are stored in the Hugging Face cache
(`~/.cache/huggingface`) and the app runs offline.

To force offline mode after the models have been downloaded:

```bash
export HF_HUB_OFFLINE=1        # Linux/macOS
# set HF_HUB_OFFLINE=1         # Windows (cmd)
# $env:HF_HUB_OFFLINE=1        # Windows (PowerShell)
streamlit run app.py
```

If a model is missing or cannot be loaded, the app does not crash. The
classification agent uses keyword rules and the response agent uses templates.

## Why This Is a Multi-Agent System

Each agent has a distinct role: classification, prioritization, and response
generation. They do not call each other directly. Instead, they communicate
through a shared state, and LangGraph orchestrates the order in which they run.
The system is also a hybrid: classification and response use machine learning
models, while priority uses deterministic rules. This separation keeps each
part focused, explainable, and easy to replace or extend.
