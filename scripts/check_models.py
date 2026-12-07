"""Check which LLM providers and models actually answer with the keys in .env.

Run:  uv run python scripts/check_models.py
      uv run python scripts/check_models.py --provider google
      uv run python scripts/check_models.py --model google_genai:gemini-3.5-flash-lite

Each check sends one tiny prompt through LangChain, the same path the notebooks use, so a
green row means `create_agent(model=<that string>)` will work. Edit CANDIDATES to test others.
"""

import argparse
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

# (provider, env var holding the key, base_url or None, model id). Groq and OpenRouter speak the
# OpenAI protocol, so ChatOpenAI with a base_url reaches them without extra packages.
CANDIDATES = [
    ("google", "GOOGLE_API_KEY", None, "gemini-3.5-flash-lite"),
    ("google", "GOOGLE_API_KEY", None, "gemini-3.5-flash"),
    ("google", "GOOGLE_API_KEY", None, "gemini-2.5-flash"),  # retired for new users: expect a 404
    ("openai", "OPENAI_API_KEY", None, "gpt-4o-mini"),
    ("groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
    ("openrouter", "OPEN_ROUTER_API_KEY", "https://openrouter.ai/api/v1", "google/gemini-3.5-flash-lite"),
]

PROMPT = "Reply with the single word: pong"


def build_model(provider: str, key: str, base_url: str | None, model: str):
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, google_api_key=key, max_retries=0)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, api_key=key, base_url=base_url, max_retries=0, timeout=30)


def short_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {text[:140]}"


def check(provider: str, env_var: str, base_url: str | None, model: str) -> tuple[bool, str]:
    key = (os.getenv(env_var) or "").strip()
    if not key:
        return False, f"{env_var} is not set in .env"
    started = time.perf_counter()
    try:
        reply = build_model(provider, key, base_url, model).invoke(PROMPT)
    except Exception as exc:  # any failure is the answer we are looking for
        return False, short_error(exc)
    return True, f"{time.perf_counter() - started:.1f}s  reply={reply.text.strip()[:30]!r}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", help="only this provider: google, openai, groq, openrouter")
    parser.add_argument("--model", help="check one extra model: <provider>:<model-id>")
    args = parser.parse_args()

    rows = list(CANDIDATES)
    if args.model:
        provider, _, model = args.model.partition(":")
        known = next((c for c in CANDIDATES if c[0] == provider), None)
        if not known or not model:
            parser.error("--model must look like google:gemini-3.5-flash-lite (provider one of the CANDIDATES)")
        rows = [(provider, known[1], known[2], model)]
    if args.provider:
        rows = [r for r in rows if r[0] == args.provider]

    failures = 0
    for provider, env_var, base_url, model in rows:
        ok, detail = check(provider, env_var, base_url, model)
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'}  {provider:<10} {model:<32} {detail}")
    print(f"\n{len(rows) - failures}/{len(rows)} working")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
