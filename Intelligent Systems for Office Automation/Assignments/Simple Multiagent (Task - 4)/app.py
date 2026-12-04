import streamlit as st

from workflow import analyze_email

st.set_page_config(page_title="Smart Email Analyzer", page_icon="✉️", layout="centered")

if "email_text" not in st.session_state:
    st.session_state.email_text = ""
if "result" not in st.session_state:
    st.session_state.result = None


def clear_results():
    st.session_state.email_text = ""
    st.session_state.result = None
    st.session_state.analyze_error = ""


st.title("Smart Email Analyzer")
st.write(
    "Paste an email below to classify it, check its priority, and get a "
    "suggested reply."
)

st.text_area(
    "Email content",
    key="email_text",
    height=250,
    placeholder="Paste your email content here...",
)

col1, col2 = st.columns(2)
with col1:
    analyze_clicked = st.button("Analyze Email", use_container_width=True)
with col2:
    st.button("Clear", use_container_width=True, on_click=clear_results)

if analyze_clicked:
    st.session_state.analyze_error = ""
    email = st.session_state.email_text
    if not email.strip():
        st.session_state.result = None
        st.session_state.analyze_error = "Please enter email content before analyzing."
    else:
        try:
            st.session_state.result = analyze_email(email)
        except Exception as error:
            st.session_state.result = None
            st.session_state.analyze_error = f"Could not analyze the email: {error}"

if st.session_state.get("analyze_error"):
    st.error(st.session_state.analyze_error)

result = st.session_state.result

if result:
    st.divider()
    st.subheader("Analysis Results")

    category_col, priority_col = st.columns(2)
    with category_col:
        st.markdown("**Email Category**")
        st.success(result.get("category", "Other"))
    with priority_col:
        st.markdown("**Priority Level**")
        priority = result.get("priority", "Low")
        if priority == "High":
            st.error(priority)
        elif priority == "Medium":
            st.warning(priority)
        else:
            st.info(priority)

    st.markdown("**Reason for Classification**")
    st.info(result.get("classification_reason", ""))

    st.markdown("**Reason for Priority**")
    st.info(result.get("priority_reason", ""))

    st.markdown("**Suggested Email Reply**")
    st.text_area(
        "Suggested reply",
        value=result.get("suggested_reply", ""),
        height=200,
        disabled=True,
        label_visibility="collapsed",
    )
