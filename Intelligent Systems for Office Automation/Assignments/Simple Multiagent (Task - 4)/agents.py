CATEGORY_KEYWORDS = { "Academic": [ "student", "project", "submission", "assignment", "exam", "class", "course", "professor", "university", "report", "thesis", "lecture", "grade", "semester",],
    "Work": [ "meeting", "deadline", "client", "office", "manager", "team", "project", "report", "schedule", "invoice", "colleague", "presentation", "task",],
    "Personal": [ "family", "friend", "birthday", "dinner", "weekend", "vacation", "congratulations", "wedding", "party", "home",],
    "Promotion": [ "sale", "discount", "offer", "deal", "coupon", "subscribe", "newsletter", "limited time", "buy now", "free", "promo",],
    "Spam": [ "lottery", "winner", "prize", "click here", "act now", "guarantee", "risk-free", "claim", "bitcoin", "urgent transfer", "you have won",],}

HIGH_PRIORITY_KEYWORDS = [ "urgent", "immediately", "asap", "deadline", "action required", "critical", "final notice",]

MEDIUM_PRIORITY_KEYWORDS = [ "important", "meeting", "reminder", "due", "submit", "review", "schedule", "request",]

RESPONSE_TEMPLATES = {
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
        "the project report before the deadline.\n\n"
        "Best regards,"
    ),
    "Other": (
        "Dear Sir/Madam,\n\n"
        "Thank you for your email.{priority_note} I will review it and respond "
        "as soon as possible.\n\n"
        "Best regards,"
    ),
}


def find_keywords(text, keywords):
    return [word for word in keywords if word in text]


def format_keyword_list(keywords):
    quoted = [f"'{word}'" for word in keywords]
    if len(quoted) == 1:
        return quoted[0]
    if len(quoted) == 2:
        return f"{quoted[0]} and {quoted[1]}"
    return f"{', '.join(quoted[:-1])}, and {quoted[-1]}"


def classify_email(state):
    email = state.get("email", "")
    text = email.lower()

    scores = {}
    matches = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        found = find_keywords(text, keywords)
        scores[category] = len(found)
        matches[category] = found

    best_category = max(scores, key=scores.get)
    best_matches = matches[best_category]

    if scores[best_category] == 0:
        category = "Other"
        reason = (
            "The email does not contain strong keywords for any specific "
            "category, so it was classified as Other."
        )
    else:
        category = best_category
        reason = (
            f"The email contains {category.lower()}-related terms such as "
            f"{format_keyword_list(best_matches)}."
        )

    return {
        "category": category,
        "classification_reason": reason,
    }


def assign_priority(state):
    email = state.get("email", "")
    category = state.get("category", "Other")
    text = email.lower()

    high_matches = find_keywords(text, HIGH_PRIORITY_KEYWORDS)
    medium_matches = find_keywords(text, MEDIUM_PRIORITY_KEYWORDS)

    if high_matches:
        priority = "High"
        reason = (
            "The email contains urgent terms such as "
            f"{format_keyword_list(high_matches)}."
        )
    elif medium_matches:
        priority = "Medium"
        reason = (
            "The email contains important terms such as "
            f"{format_keyword_list(medium_matches)}."
        )
    elif category in ("Spam", "Promotion"):
        priority = "Low"
        reason = (
            f"The email was classified as {category.lower()} and does not "
            "contain any urgent keywords."
        )
    else:
        priority = "Low"
        reason = "No urgent or important keywords were found in the email."

    return {
        "priority": priority,
        "priority_reason": reason,
    }


def suggest_response(state):
    email = state.get("email", "")
    text = email.lower()
    category = state.get("category", "Other")
    priority = state.get("priority", "Low")

    if priority == "High":
        priority_note = (
            " I understand this is urgent and will prioritize it right away."
        )
    elif priority == "Medium":
        priority_note = " I will review it and respond in a timely manner."
    else:
        priority_note = ""

    template = RESPONSE_TEMPLATES.get(category, RESPONSE_TEMPLATES["Other"])
    reply = template.format(priority_note=priority_note)

    if "reminder" in text and "Thank you for your email." in reply:
        reply = reply.replace(
            "Thank you for your email.", "Thank you for the reminder."
        )

    return {"suggested_reply": reply}
