import os

from openai import OpenAI

import config
from core import ChatMessage  # reuse the TypedDict from core.py

# Optional: Gemini client (google-genai). Only used if provider="gemini".
try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # google-genai not installed
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]


class LLMError(RuntimeError):
    """Raised when something goes wrong talking to an LLM API."""


def _get_api_key(env_name: str) -> str:
    """Fetch an API key from the environment or raise a clear error."""
    key = os.getenv(env_name)
    if not key:
        raise LLMError(f"Missing API key. Set the environment variable {env_name}.")
    return key


def _gemini_text(response: object) -> str:
    """Extract text robustly (Gemini can return partial/empty response.text)."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    # Fallback: join any text parts from candidates
    out: list[str] = []
    try:
        for cand in getattr(response, "candidates", []) or []:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                t = getattr(part, "text", None)
                if isinstance(t, str) and t:
                    out.append(t)
    except Exception:
        pass

    return "".join(out).strip()


def chat_completion(
    messages: list[ChatMessage],
    *,
    provider: str = "openai",
    model: str | None = None,
    temperature: float = 0.4,
    max_output_tokens: int = 800,
) -> str:
    """
    Thin wrapper around different LLM providers.

    - provider="openai" -> OpenAI chat.completions.create
    - provider="gemini" -> Google Gemini text generation
    """
    if provider == "openai":
        client = OpenAI(api_key=_get_api_key(config.OPENAI_API_KEY_ENV))

        try:
            response = client.chat.completions.create(
                model=model or config.DEFAULT_MODEL,
                messages=messages,
                temperature=float(temperature),
                max_tokens=max_output_tokens,
            )
        except Exception as exc:
            raise LLMError(f"LLM request failed (OpenAI): {exc}") from exc

        try:
            content = response.choices[0].message.content or ""
            return content.strip()
        except Exception as exc:
            raise LLMError("Unexpected response format from OpenAI API.") from exc

    elif provider == "gemini":
        if genai is None or genai_types is None:
            raise LLMError(
                "Gemini support is not available because the `google-genai` package "
                "is not installed. Run `pip install google-genai` or choose an OpenAI model."
            )

        system_instruction = "\n\n".join(
            m.get("content", "")
            for m in messages
            if m.get("role") == "system" and m.get("content")
        ).strip()

        user_prompt = "\n\n".join(
            m.get("content", "")
            for m in messages
            if m.get("role") != "system" and m.get("content")
        ).strip()

        if not user_prompt:
            raise LLMError("Nothing to send to Gemini (empty user prompt).")

        # Create client (defensive: works even if SDK surface changes slightly)
        gclient = genai.Client(
            api_key=_get_api_key(config.GEMINI_API_KEY_ENV),
            http_options=genai_types.HttpOptions(api_version="v1beta"),
        )


        cfg_kwargs: dict[str, object] = {
            "temperature": float(temperature),
            "max_output_tokens": int(max_output_tokens),
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction

        # Optional: disable "thinking" if supported (helps avoid tiny/partial outputs)
        if hasattr(genai_types, "ThinkingConfig"):
            cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=0)

        try:
            response = gclient.models.generate_content(
                model=model or config.DEFAULT_GEMINI_MODEL,
                contents=user_prompt,
                config=genai_types.GenerateContentConfig(**cfg_kwargs),
            )
        except Exception as exc:
            raise LLMError(f"LLM request failed (Gemini): {exc}") from exc

        text = _gemini_text(response)
        if not text:
            raise LLMError(
                "Gemini returned an empty/partial response. Try again, or increase max_output_tokens."
            )
        return text

    else:
        raise LLMError(f"Unknown LLM provider: {provider}")
