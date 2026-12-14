import json
import os
import subprocess
import urllib.request

EXCLUDED_PATHS = (
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "dist/",
    "build/",
)


def get_filtered_diff(base_ref: str, head_ref: str, max_chars: int) -> str:
    cmd = ["git", "diff", f"{base_ref}...{head_ref}", "--", "."]
    exclude_args = [f":(exclude){p}" for p in EXCLUDED_PATHS]
    raw = subprocess.check_output(cmd + exclude_args, text=True, errors="replace")
    return raw[:max_chars]


def call_gemini(prompt: str) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY fehlt")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_openai_compatible(url: str, env_key: str, model: str, prompt: str) -> str:
    key = os.environ.get(env_key)
    if not key:
        raise RuntimeError(f"{env_key} fehlt")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def orchestrate_review(diff_text: str) -> str:
    prompt = (
        "Prüfe diesen Git-Diff knapp auf Bugs, Sicherheitsrisiken und fehlende Tests. "
        "Antworte auf Deutsch mit kurzen Stichpunkten:\n\n" + diff_text
    )
    providers = [
        ("Gemini", lambda: call_gemini(prompt)),
        (
            "Groq",
            lambda: call_openai_compatible(
                "https://api.groq.com/openai/v1/chat/completions",
                "GROQ_API_KEY",
                "llama-3.3-70b-versatile",
                prompt,
            ),
        ),
        (
            "OpenRouter",
            lambda: call_openai_compatible(
                "https://openrouter.ai/api/v1/chat/completions",
                "OPENROUTER_API_KEY",
                "openrouter/free",
                prompt,
            ),
        ),
    ]
    errors = []
    for name, fn in providers:
        try:
            result = fn().strip()
            if result:
                return f"**Modell-Quelle:** {name}\n\n{result}"
        except Exception as exc:
            errors.append(f"- {name}: {exc}")
    raise RuntimeError("Alle Anbieter fehlgeschlagen:\n" + "\n".join(errors))


if __name__ == "__main__":
    base_ref = os.environ["BASE_REF"]
    head_ref = os.environ["HEAD_REF"]
    max_chars = int(os.environ.get("MAX_CHARS", "8000"))
    diff = get_filtered_diff(base_ref, head_ref, max_chars)
    if not diff.strip():
        print("Kein relevanter Diff vorhanden.")
        raise SystemExit(0)
    print(orchestrate_review(diff))
