# GetView — AI Interview Practice App (LLM Foundations Project)

Streamlit single-page interview practice app for the **“Foundations of LLM Application Development”** sprint (Turing College).  
Uses prompt engineering + OpenAI/Gemini APIs to generate a focused prep plan (questions + guidance).

## What it does
- Input: practice goal, optional job description, difficulty, coach style, model/provider, temperature
- Output: focus areas, 3–5 practice questions, what a strong answer includes, next steps

## Tech
- Python + Streamlit
- OpenAI API (`openai`)
- Gemini API (`google-genai`)

## Models
- OpenAI: `gpt-4.1-mini` (default), `gpt-4o`
- Gemini: `gemini-2.5-flash`

## Prompt engineering
Includes **5 system prompt styles**:
- Zero-shot coach
- Few-shot example-led coach
- Planning coach (CoT internal, final answer only)
- Behavioral / STAR coach
- Technical / system-design coach

## Guardrails (security)
- Validates inputs (empty + length limits)
- Blocks obvious harmful/out-of-scope + cheating requests (keyword list)
- Blocks common prompt-injection patterns (e.g., “ignore previous instructions”)

## Project structure
- `app.py` — Streamlit UI
- `core.py` — prompts, message building, validation/guardrails
- `llm_client.py` — OpenAI + Gemini wrapper
- `config.py` — settings (models, env var names, limits)
- `requirements.txt` — dependencies
- `index.html` / `styles.css` — optional landing page styling
- `media/` — images for the website

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="YOUR_OPENAI_KEY"
export GEMINI_API_KEY="YOUR_GEMINI_KEY"

streamlit run app.py
