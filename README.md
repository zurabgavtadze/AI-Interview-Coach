# GetView

AI Interview Coach for focused interview practice. GetView helps users turn a role, job description, or interview goal into a structured prep session with tailored questions, strong-answer guidance, and next steps.

## Summary

This is a Streamlit-based portfolio project for interview preparation. It uses prompt engineering and multiple LLM providers to generate practical interview practice plans for technical and behavioral interviews.

## Features

- Build a practice session from a career goal or job description
- Choose interview difficulty and coach style
- Switch between OpenAI and Gemini models
- Tune temperature for more focused or more creative output
- Generate:
  - focus areas
  - 3 to 5 practice questions
  - what a strong answer should include
  - next-step suggestions
- Includes input validation and basic guardrails against unsafe or irrelevant prompts

## Stack

- Python
- Streamlit
- OpenAI API
- Google Gemini API
- HTML/CSS for the landing page

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your API keys:

```bash
export OPENAI_API_KEY="your_openai_key"
export GEMINI_API_KEY="your_gemini_key"
```

## Run

```bash
streamlit run app.py
```

## What I Learned

- Prompt engineering with multiple system prompt styles
- Designing a focused LLM workflow for a real user task
- Building a Streamlit interface for an AI-powered product
- Working with more than one model provider
- Adding validation and basic safety guardrails for user inputs
- Structuring an AI project for public presentation and portfolio use
