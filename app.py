
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Gmail Smart Reply",
    page_icon="📧",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

# Load custom styling
css_path = BASE_DIR / "style.css"

if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )
else:
    st.warning("style.css was not found.")


# Header
st.markdown(
    """
    <div class="main-header">
        <div class="logo">✉️</div>
        <h1>Gmail Smart Reply</h1>
        <p>AI-powered email response suggestions</p>
    </div>
    """,
    unsafe_allow_html=True
)


# Incoming email section
st.markdown("### 📩 Compose your email context")

with st.container(border=True):

    sender = st.text_input(
        "From",
        placeholder="e.g. Sanjana"
    )

    subject = st.text_input(
        "Subject",
        placeholder="e.g. Let's meet tomorrow"
    )

    email_text = st.text_area(
        "Email message",
        placeholder="Paste the email you received here...",
        height=160
    )

    generate = st.button(
        "✨ Generate Smart Replies",
        use_container_width=True,
        type="primary"
    )


# Generate replies using both ML models
if generate:

    if email_text.strip():

        st.session_state["suggestions"] = []
        st.session_state["edited_reply"] = ""
        st.session_state["selected_number"] = None

        suggestions = []

        # TF-IDF model
        try:
            from smart_reply_engine import generate_replies

            tfidf_results = generate_replies(
                email_text,
                top_k=3
            )

            for result in tfidf_results:
                suggestions.append({
                    "model": "TF-IDF",
                    "reply": result["reply"],
                    "score": result["similarity_score"],
                    "matched_email": result.get("matched_email", "")
                })

        except Exception as e:
            st.error(f"TF-IDF model error: {e}")


        # LSTM model
        try:
            from email_lstm_predict import predict_email_reply

            lstm_results = predict_email_reply(
                email_text,
                top_k=3
            )

            for result in lstm_results:
                suggestions.append({
                    "model": "LSTM",
                    "reply": result["reply"],
                    "score": result["matching_score"],
                    "matched_email": ""
                })

        except Exception as e:
            st.error(f"LSTM model error: {e}")


        st.session_state["suggestions"] = suggestions

        if suggestions:
            st.success(
                f"Generated {len(suggestions)} suggestions successfully!"
            )
        else:
            st.warning("No suggestions were generated.")

    else:
        st.warning("Please enter an email message first.")


# Suggestions section
if st.session_state.get("suggestions"):

    st.markdown("### 💡 Suggested Replies")

    st.caption(
        "Choose the reply that best suits your conversation."
    )

    for i, suggestion in enumerate(
        st.session_state["suggestions"]
    ):

        with st.container(border=True):

            st.markdown(
                f"**{suggestion['model']} — SUGGESTION "
                f"{i + 1 if suggestion['model'] == 'TF-IDF' else sum(1 for s in st.session_state['suggestions'][:i + 1] if s['model'] == 'LSTM')}**"
            )

            st.write(suggestion["reply"])

            if suggestion["model"] == "TF-IDF":
                st.caption(
                    f"TF-IDF similarity: {suggestion['score']:.4f}"
                )
            else:
                st.caption(
                    f"LSTM model score: {suggestion['score']:.4f}"
                )

            if suggestion["matched_email"]:
                with st.expander("View matched email"):
                    st.write(suggestion["matched_email"])

            if st.button(
                "Use this reply",
                key=f"use_reply_{i}",
                use_container_width=True
            ):

                st.session_state["edited_reply"] = suggestion["reply"]
                st.session_state["selected_number"] = i + 1


    # Editing section
    st.markdown("### ✏️ Edit your reply")

    if st.session_state.get("selected_number"):
        st.caption(
            f"Selected suggestion: "
            f"{st.session_state['selected_number']}"
        )

    edited_reply = st.text_area(
        "Your reply",
        key="edited_reply",
        height=130,
        placeholder="Select a suggestion above or write your own reply..."
    )

    st.markdown("**Copy-ready reply**")

    if edited_reply.strip():
        st.code(
            edited_reply,
            language=None
        )

        st.caption(
            "Use the copy icon on the reply box to copy your text."
        )


# Footer
st.divider()

st.caption(
    "Gmail Smart Reply Prototype | "
    "Always review suggestions before use."
)
