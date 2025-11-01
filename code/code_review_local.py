import subprocess
import json

# import sys
import os
import ast
import textwrap
import shutil
import requests
import argparse  # <-- Make sure this is imported
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import List


def run_flake8(path: str) -> List[str]:
    if not shutil.which("flake8"):
        print("flake8 not found, skipping...")
        return []
    p = subprocess.run(
        ["flake8", path, "--format=json"], capture_output=True, text=True
    )
    try:
        out = json.loads(p.stdout) if p.stdout else {}
        issues = []
        for f, items in out.items():
            for it in items:
                issues.append(f"{f}:{it.get('line')} {it.get('code')} {it.get('text')}")
        return issues
    except Exception:
        return p.stdout.splitlines() if p.stdout else []


def ast_checks(path: str) -> List[str]:
    issues = []
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(f"Bare except at line {node.lineno}")
    return issues


def call_local_llm(
    prompt: str,
    api_url="http://127.0.0.1:4891/v1/chat/completions",
    model_name: str = "Phi-3 Mini Instruct",  # <-- Has a default model
) -> str:
    """
    Calls the GPT4All API server, which uses an OpenAI-compatible format.
    """
    print(f"Connecting to GPT4All API at {api_url}...")

    # Create the payload in the correct chat format
    payload = {
        "model": model_name,  # <-- Model parameter is NOW INCLUDED
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "stream": False,
    }

    print(f"Requesting model: {model_name}")

    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=(500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    # Increased 5-minute (300s) read timeout for slow CPUs
    timeout = (10, 300)

    try:
        r = session.post(api_url, json=payload, timeout=timeout)
        r.raise_for_status()  # Raises HTTPError for 4xx/5xx responses

        data = r.json()
        content = data["choices"][0]["message"]["content"]
        return content.strip()

    except requests.exceptions.HTTPError as e:
        # Print the server's error message (like "model not found")
        print(
            f"API returned HTTP {e.response.status_code}. Response: {e.response.text}"
        )
        return f"Error: API request failed. {e.response.text}"
    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        return "Error: Failed to connect to API. Is GPT4All running with the API server enabled?"
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
        print(
            f"Error parsing API response: {e}. Full response: {getattr(r, 'text', 'N/A')}"
        )
        return "Error: Could not parse the response from the model."


def build_prompt(filename: str, code: str, static_findings: List[str]) -> str:
    prompt = f"""
You are an expert software engineer performing a short, structured code review.

File: {filename}

Static findings:
{chr(10).join("- " + s for s in static_findings) if static_findings else "None"}

Code:
---
{code}
---

Tasks:
1. Briefly summarize what this code does.
2. List potential issues (bugs, readability, performance, security).
3. Suggest specific improvements with explanations.
4. Optionally show a fixed code snippet or diff.
5. Output should be concise and human-readable.

Answer:
"""
    return textwrap.dedent(prompt)


# --- THIS FUNCTION IS NOW CORRECT ---
def main(path: str, api_url: str, model_name: str):
    if not os.path.exists(path):
        print("File not found:", path)
        return
    with open(path, "r", encoding="utf-8") as f:
        code = f.read()

    static_issues = run_flake8(path) + ast_checks(path)
    prompt = build_prompt(os.path.basename(path), code, static_issues)

    print("Sending to local LLM...")
    # Pass the model_name to the API call
    result = call_local_llm(prompt, api_url=api_url, model_name=model_name)

    print("\n--- AI Code Review ---\n")
    print(result)


# --- THIS BLOCK IS NOW CORRECT ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform an AI-powered code review.")

    parser.add_argument("file_path", help="The path to the Python file to review.")

    parser.add_argument(
        "--api_url",
        default="http://127.0.0.1:4891/v1/chat/completions",
        help="The API endpoint for the local LLM.",
    )

    # --- THIS IS THE FIX ---
    # We set a default model. This is the simplest, most reliable fix.
    parser.add_argument(
        "--model",
        default="Phi-3 Mini Instruct",  # <-- SETS A SANE DEFAULT
        help="The name of the model to use. Defaults to 'Phi-3 Mini Instruct'.",
    )

    args = parser.parse_args()

    main(args.file_path, args.api_url, args.model)
