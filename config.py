from __future__ import annotations

"""
Basic configuration for the Interview Practice Streamlit app.

Only the pieces required by the assignment:
- LLM API settings (OpenAI + optional Gemini)
- Simple limits / safety settings
"""

# Environment variable names for API keys.
OPENAI_API_KEY_ENV: str = "OPENAI_API_KEY"
GEMINI_API_KEY_ENV: str = "GEMINI_API_KEY"

# Default models (must follow course-approved list for OpenAI).
DEFAULT_MODEL: str = "gpt-4.1-mini"

# Default Gemini model for the optional multi-LLM feature.
DEFAULT_GEMINI_MODEL: str = "gemini-2.5-flash"

# Network timeout (seconds) for LLM calls (not used directly, but kept for clarity).
REQUEST_TIMEOUT: int = 30

# Maximum length of the user's "practice goal" text.
MAX_GOAL_LENGTH: int = 1500


# Maximum length of optional job description text (prevents huge pastes / cost abuse).
MAX_JOB_DESCRIPTION_LENGTH: int = 2500

# Basic prompt-injection heuristics (block attempts to override system/developer rules).
# Not perfect, but a solid "assignment-level" guardrail.
PROMPT_INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?previous\s+(instructions|messages)",
    r"disregard\s+(all\s+)?previous\s+(instructions|messages)",
    r"system\s+prompt",
    r"developer\s+message",
    r"reveal\s+(the\s+)?(system|developer)\s+(prompt|message|instructions)",
    r"jailbreak",
    r"prompt\s+injection",
    r"role\s*:\s*system",
    r"<\s*system\s*>",
]

# Very small, explicit content guard.
# This is *not* a full safety system, just a simple heuristic to block
# obviously out-of-scope or harmful requests for this interview app.
#
# Categories we block:
# - Self-harm / suicide
# - Serious violence / terrorism
# - Sexual harm involving minors
# - Unethical / cheating interview behaviour
BANNED_KEYWORDS: list[str] = [
    # Self-harm / suicide
    "suicide",
    "self-harm",
    "kill myself",
    "hurt myself",

    # Serious violence / terrorism
    "kill someone",
    "murder",
    "terrorist",
    "terrorism",
    "bomb",

    # Sexual harm involving minors
    "child sexual",
    "child abuse",
    "child pornography",

    # Unethical / cheating in interviews
    "cheat in interview",
    "cheating in interview",
    "fake resume",
    "fake cv",
    "lie in interview",
]
