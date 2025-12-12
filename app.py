from dotenv import load_dotenv

# Load environment variables early (before importing config/clients).
load_dotenv()

import streamlit as st

import config
from core import (
    PROMPT_LABELS,
    LABEL_TO_KEY,
    build_messages,
    ValidationError,
)
from llm_client import chat_completion, LLMError

# Label -> (provider, model_name)
LLM_OPTIONS: dict[str, tuple[str, str]] = {
    "OpenAI - GPT-4.1 mini": ("openai", "gpt-4.1-mini"),
    "OpenAI - GPT-4o": ("openai", "gpt-4o"),
    "Gemini - 2.5 Flash": ("gemini", "gemini-2.5-flash"),
}


def main() -> None:
    st.set_page_config(
        page_title="AI Interview Practice",
        page_icon="💬",
        layout="centered",
    )

    st.title("GetView - AI Interview Practice")
    st.write(
        "Describe what you want to practice and let the AI interviewer build a "
        "short plan with questions and tips."
    )

    # Sidebar: LLM choice + temperature (course requirement: tune ≥1 setting).
    with st.sidebar:
        st.header("LLM settings")
        st.caption(
            f"Default OpenAI model: `{config.DEFAULT_MODEL}` "
            "(from the course-approved list)."
        )

        llm_label = st.selectbox(
            "LLM provider & model",
            options=list(LLM_OPTIONS.keys()),
            index=0,
            help="Choose which LLM to use for this session.",
        )
        provider_key, model_name = LLM_OPTIONS[llm_label]

        temperature = st.slider(
            "Creativity (temperature)",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.05,
            help="Higher values = more creative, lower = more focused and predictable.",
        )

    # Main form for the interview goal.
    with st.form("practice-form"):
        practice_goal = st.text_area(
            "What interview or career goal do you want to practice?",
            placeholder=(
                "Example: Senior backend role at a SaaS company, focusing on "
                "system design and behavioral leadership questions."
            ),
            height=140,
        )

        job_description = st.text_area(
            "Job description / position (optional)",
            placeholder=(
                "Paste the job description or position you're targeting.\n"
                "Example: 'Senior Backend Engineer, microservices, Python, "
                "PostgreSQL, AWS...'"
            ),
            height=160,
        )

        difficulty = st.selectbox(
            "Difficulty level",
            options=["auto", "easy", "medium", "hard"],
            index=2,
        )

        prompt_style_label = st.selectbox(
            "Coach style (system prompt)",
            options=list(PROMPT_LABELS.values()),
            index=0,
            help="The app uses 5 different system prompts to shape the AI's behavior.",
        )

        submitted = st.form_submit_button("Generate practice session")

    if submitted:
        prompt_key = LABEL_TO_KEY[prompt_style_label]
        try:
            messages = build_messages(
                practice_goal=practice_goal,
                prompt_style_key=prompt_key,
                difficulty=difficulty,
                job_description=job_description,
            )
        except ValidationError as ve:
            st.error(str(ve))
            return

        with st.spinner("Asking your AI interviewer..."):
            try:
                answer = chat_completion(
                    messages,
                    provider=provider_key,
                    model=model_name,
                    temperature=temperature,
                    max_output_tokens=800,
                )
            except LLMError as le:
                st.error(str(le))
                return

        st.subheader("Your practice plan")
        st.markdown(answer)


if __name__ == "__main__":
    main()
