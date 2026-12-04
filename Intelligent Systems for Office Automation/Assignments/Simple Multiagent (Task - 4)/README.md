# Smart Email Analyzer

A simple offline multi-agent email analyzer built with Python, LangGraph, and Streamlit.

The application analyzes an email with three agents:

1. **Email Classification Agent** - classifies the email as Work, Personal, Promotion, Spam, Academic, or Other.
2. **Email Priority Agent** - assigns High, Medium, or Low priority based on urgency keywords.
3. **Email Response Suggestion Agent** - generates a suitable reply using category-based templates.

The agents run in a sequential LangGraph workflow and share information through a common state:

```
Email Input -> Classification Agent -> Priority Agent -> Response Suggestion Agent -> Final Report
```

No API keys, external LLMs, cloud services, or internet access are required.

## Project Structure

```
smart_email_analyzer/
├── app.py
├── agents.py
├── workflow.py
├── requirements.txt
└── README.md
```

- `app.py` - Streamlit user interface.
- `agents.py` - keyword-based logic for all three agents.
- `workflow.py` - shared state and LangGraph workflow.
- `requirements.txt` - Python packages.
- `README.md` - setup and usage instructions.

## Installation

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

## Usage

1. Paste an email into the text area.
2. Click **Analyze Email**.
3. Review the category, priority, reasons, and suggested reply.
4. Click **Clear** to reset the input and results.

## Example

Input:

```
Dear Student, Your project submission deadline is tomorrow.
Please submit your final report immediately.
```

Output:

- **Category:** Academic
- **Priority:** High
- **Classification Reason:** The email contains academic-related terms such as 'student', 'project', 'submission', and 'report'.
- **Priority Reason:** The email contains urgent terms such as 'immediately' and 'deadline'.
- **Suggested Reply:** A professional reminder response acknowledging the deadline.
