"""Agents used by the Smart Email Analyzer.

Each agent receives the shared state dictionary, adds its own results to it,
and returns the updated state. The agents are intentionally independent:
the classification agent can use a Hugging Face model or keyword fallback, the
priority agent is fully rule-based, and the response agent can use a Hugging
Face model or category-based templates.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

# Shared state type used by the agents. The LangGraph state definition lives in
# workflow.py; using a plain dictionary here keeps this module import-safe.
EmailState = Dict[str, Any]

# Hugging Face models. Both run locally after the first download.
CLASSIFIER_MODEL = "typeform/distilbert-base-uncased-mnli"
GENERATOR_MODEL = "google/flan-t5-base"

# Categories shown to the zero-shot classifier and used by the fallback.
CATEGORIES = ["Work", "Personal", "Promotion", "Spam", "Academic", "Other"]

# Keywords used by the fallback classifier and to explain model predictions.
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Academic": [
        "student",
        "project",
        "submission",
        "submit",
        "assignment",
        "exam",
        "class",
        "course",
        "professor",
        "university",
        "report",
        "thesis",
        "lecture",
        "grade",
        "semester",
        "deadline",
    ],
    "Work": [
        "meeting",
        "deadline",
        "client",
        "office",
        "manager",
        "team",
        "project",
        "report",
        "schedule",
        "invoice",
        "colleague",
        "presentation",
        "task",
    ],
    "Personal": [
        "family",
        "friend",
        "birthday",
        "dinner",
        "weekend",
        "vacation",
        "congratulations",
        "wedding",
        "party",
        "home",
    ],
    "Promotion": [
        "sale",
        "discount",
        "offer",
        "deal",
        "coupon",
        "subscribe",
        "newsletter",
        "limited time",
        "buy now",
        "free",
        "promo",
    ],
    "Spam": [
        "lottery",
        "winner",
        "prize",
        "click here",
        "act now",
        "guarantee",
        "risk-free",
        "claim",
        "bitcoin",
        "urgent transfer",
        "you have won",
    ],
}

# Priority rules. These deliberately match the specification exactly.
HIGH_PRIORITY_KEYWORDS = [
    "urgent",
    "immediately",
    "asap",
    "deadline",
    "today",
    "tomorrow",
    "final notice",
    "overdue",
]

MEDIUM_PRIORITY_KEYWORDS = [
    "soon",
    "this week",
    "reminder",
    "follow up",
    "follow-up",
    "please review",
]

# Reply templates used whenever the generation model is unavailable or returns
# an unusable answer. Each category has its own polite, professional reply.
RESPONSE_TEMPLATES: Dict[str, str] = {
    "Work": (
        "Dear Sir/Madam,\n\n"
        "Thank you for your email.{priority_note} I have reviewed the details "
        "and will follow up with the requested information shortly.\n\n"
        "Best regards,"
    ),
    "Personal": (
        "Dear Sir/Madam,\n\n"
        "Thank you for your message.{priority_note} I will get back to you soon.\n\n"
        "Best regards,"
    ),
    "Promotion": (
        "Dear Sir/Madam,\n\n"
        "Thank you for sharing this offer. I will review it and get in touch "
        "if I am interested.\n\n"
        "Best regards,"
    ),
    "Spam": (
        "No reply is recommended. This email appears to be spam and should be "
        "ignored or reported."
    ),
    "Academic": (
        "Dear Sir/Madam,\n\n"
        "Thank you for the reminder.{priority_note} I will complete and submit "
        "the required work before the deadline.\n\n"
        "Best regards,"
    ),
    "Other": (
        "Dear Sir/Madam,\n\n"
        "Thank you for your email.{priority_note} I will review it and respond "
        "as soon as possible.\n\n"
        "Best regards,"
    ),
}


def _find_keywords(text: str, keywords: List[str]) -> List[str]:
    """Return the keywords or phrases that appear in ``text``.

    Matching is case-insensitive and respects word boundaries, so ``free`` does
    not match ``freedom``. Multi-word phrases such as ``final notice`` also work.
    """
    lowered = text.lower()
    found: List[str] = []
    for keyword in keywords:
        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
        if re.search(pattern, lowered):
            found.append(keyword)
    return found


def _format_keyword_list(keywords: List[str]) -> str:
    """Format a list of keywords as quoted prose, for example ``'a' and 'b'``."""
    quoted = [f"'{keyword}'" for keyword in keywords]
    if len(quoted) == 1:
        return quoted[0]
    if len(quoted) == 2:
        return f"{quoted[0]} and {quoted[1]}"
    return f"{', '.join(quoted[:-1])}, and {quoted[-1]}"


def _all_matched_keywords(text: str) -> List[str]:
    """Collect all category keywords found in the text, without duplicates."""
    matched: List[str] = []
    for keywords in CATEGORY_KEYWORDS.values():
        for keyword in _find_keywords(text, keywords):
            if keyword not in matched:
                matched.append(keyword)
    return matched


def _keyword_classification(text: str) -> Tuple[str, float, List[str]]:
    """Classify an email using keyword counts as a fallback.

    Returns the best category, a simple confidence estimate, and the keywords
    that supported the decision.
    """
    matches_by_category = {
        category: _find_keywords(text, keywords)
        for category, keywords in CATEGORY_KEYWORDS.items()
    }

    best_category = max(
        CATEGORY_KEYWORDS.keys(),
        key=lambda category: len(matches_by_category[category]),
    )
    best_matches = matches_by_category[best_category]

    if not best_matches:
        return "Other", 0.0, []

    # A small, understandable heuristic: more matched keywords means slightly
    # more confidence, capped at 95%.
    confidence = min(0.95, 0.55 + 0.08 * len(best_matches))
    return best_category, round(confidence, 2), best_matches


@lru_cache(maxsize=1)
def get_classifier() -> Optional[Any]:
    """Load and cache the zero-shot classification pipeline.

    Returns ``None`` if transformers is missing or the model cannot be loaded,
    which lets the classification agent use its keyword fallback.
    """
    try:
        from transformers import pipeline

        return pipeline("zero-shot-classification", model=CLASSIFIER_MODEL)
    except Exception as exc:  # Network, disk, dependency, or model errors.
        logging.warning("Could not load classification model: %s", exc)
        return None


@lru_cache(maxsize=1)
def get_generator() -> Optional[Any]:
    """Load and cache the text2text generation pipeline.

    Returns ``None`` if transformers is missing or the model cannot be loaded,
    which lets the response agent use its template fallback.
    """
    try:
        from transformers import pipeline

        return pipeline("text2text-generation", model=GENERATOR_MODEL)
    except Exception as exc:  # Network, disk, dependency, or model errors.
        logging.warning("Could not load generation model: %s", exc)
        return None


def classification_agent(state: EmailState) -> EmailState:
    """Classify the email into one of the configured categories.

    Uses the Hugging Face zero-shot model when available. If the model is not
    available, or inference fails, keyword-based classification is used.
    """
    updated = dict(state)
    email = str(updated.get("email", "")).strip()

    if not email:
        updated.update(
            {
                "category": "Other",
                "confidence": 0.0,
                "classification_reason": "No email content was provided.",
            }
        )
        return updated

    classifier = get_classifier()

    if classifier is not None:
        try:
            prediction = classifier(
                email,
                candidate_labels=CATEGORIES,
                hypothesis_template="This email is about {}.",
            )
            category = prediction["labels"][0]
            confidence = float(prediction["scores"][0])

            related = _find_keywords(
                email, CATEGORY_KEYWORDS.get(category, [])
            )
            if not related:
                related = _all_matched_keywords(email)

            reason = (
                f"Model predicted '{category}' "
                f"({confidence:.0%} confidence)."
            )
            if related:
                reason += (
                    " Related terms found: "
                    f"{_format_keyword_list(related)}."
                )

            updated.update(
                {
                    "category": category,
                    "confidence": round(confidence, 4),
                    "classification_reason": reason,
                }
            )
            return updated
        except Exception as exc:
            logging.warning("Classification model failed: %s", exc)

    # Fallback: keyword-based classification.
    category, confidence, related = _keyword_classification(email)
    if category == "Other":
        reason = (
            "Keyword fallback found no strong category keywords, so the email "
            "was classified as Other."
        )
    else:
        reason = (
            f"Keyword fallback predicted '{category}' "
            f"({confidence:.0%} confidence). Related terms found: "
            f"{_format_keyword_list(related)}."
        )

    updated.update(
        {
            "category": category,
            "confidence": confidence,
            "classification_reason": reason,
        }
    )
    return updated


def priority_agent(state: EmailState) -> EmailState:
    """Assign High, Medium, or Low priority using keyword rules."""
    updated = dict(state)
    email = str(updated.get("email", ""))
    category = str(updated.get("category", "Other"))

    high_matches = _find_keywords(email, HIGH_PRIORITY_KEYWORDS)
    medium_matches = _find_keywords(email, MEDIUM_PRIORITY_KEYWORDS)

    if high_matches:
        priority = "High"
        reason = (
            "The email contains urgent terms such as "
            f"{_format_keyword_list(high_matches)}."
        )
    elif medium_matches:
        priority = "Medium"
        reason = (
            "The email contains important terms such as "
            f"{_format_keyword_list(medium_matches)}."
        )
    else:
        priority = "Low"
        if category in ("Spam", "Promotion"):
            reason = (
                f"The email was classified as {category.lower()} and does not "
                "contain any urgent or important keywords."
            )
        else:
            reason = (
                "No high or medium priority keywords were found in the email."
            )

    updated.update({"priority": priority, "priority_reason": reason})
    return updated


def _template_reply(category: str, priority: str) -> str:
    """Build a category-based reply, adding urgency for High priority."""
    if priority == "High":
        priority_note = (
            " I understand this is urgent and will prioritize it right away."
        )
    elif priority == "Medium":
        priority_note = " I will review it and respond in a timely manner."
    else:
        priority_note = ""

    template = RESPONSE_TEMPLATES.get(category, RESPONSE_TEMPLATES["Other"])
    return template.format(priority_note=priority_note)


def response_agent(state: EmailState) -> EmailState:
    """Generate a short professional reply with a local model or templates.

    The model output is only accepted when it is a non-empty string of at least
    15 characters. Otherwise the category-based template fallback is used.
    """
    updated = dict(state)
    email = str(updated.get("email", "")).strip()
    category = str(updated.get("category", "Other"))
    priority = str(updated.get("priority", "Low"))

    generator = get_generator()

    if generator is not None and email:
        try:
            prompt = (
                "Write a short, polite, professional email reply in the first "
                f"person. The email category is {category} and the priority is "
                f"{priority}. Respond to this email:\n\n{email}"
            )
            output = generator(
                prompt,
                max_new_tokens=160,
                do_sample=False,
                truncation=True,
            )
            generated = ""
            if output and isinstance(output, list):
                generated = str(output[0].get("generated_text", "")).strip()

            if len(generated) >= 15:
                updated.update(
                    {
                        "suggested_reply": generated,
                        "reply_source": "Hugging Face model",
                    }
                )
                return updated
        except Exception as exc:
            logging.warning("Response generation model failed: %s", exc)

    # Fallback: category-based templates.
    updated.update(
        {
            "suggested_reply": _template_reply(category, priority),
            "reply_source": "Template fallback",
        }
    )
    return updated
