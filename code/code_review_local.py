import subprocess
import json

# import sys
import os
import ast
import textwrap
import shutil
import requests
import argparse
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import List, Tuple

# --- New Import for Complexity Checks ---
try:
    from radon.visitors import ComplexityVisitor
except ImportError:
    print(
        "Warning: `radon` library not found. Cyclomatic complexity checks will be skipped."
    )
    print("Install with: pip install radon")
    ComplexityVisitor = None


def run_flake8(path: str) -> List[str]:
    """Runs flake8 and returns a list of formatted issues."""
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


def ast_checks(path: str, code: str) -> List[str]:
    """Runs AST checks for "bare excepts"."""
    issues = []
    try:
        tree = ast.parse(code, filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                issues.append(f"{path}:{node.lineno} Found bare 'except:' clause.")
    except SyntaxError as e:
        issues.append(f"{path}:{e.lineno} SyntaxError: {e.msg}")
    return issues


def run_radon_checks(path: str, code: str) -> List[str]:
    """Runs cyclomatic complexity checks using radon."""
    if not ComplexityVisitor:
        return []  # Radon not installed

    issues = []
    try:
        visitor = ComplexityVisitor.from_code(code)
        for block in visitor.functions:
            name = block.name
            if block.is_method:
                name = f"{block.classname}.{name}"

            if block.complexity > 10:  # Configurable threshold
                issues.append(
                    f"{path}:{block.lineno} High complexity: '{name}' has a complexity of {block.complexity} (max 10)."
                )
    except Exception as e:
        issues.append(f"{path}:0 Radon complexity check failed: {e}")
    return issues


def get_static_findings(path: str, code: str) -> List[str]:
    """Combines all static analysis checks."""
    print("Running static analysis (flake8, ast, radon)...")
    # Flake8 runs on the file path
    flake8_issues = run_flake8(path)
    # AST and Radon run on the code content
    ast_issues = ast_checks(path, code)
    radon_issues = run_radon_checks(path, code)
    return flake8_issues + ast_issues + radon_issues


def get_staged_diff(path: str) -> str | None:
    """Gets the staged diff for a specific file."""
    if not shutil.which("git"):
        return None  # Git not installed

    try:
        # Get the full path relative to the git root
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        # Use os.path.normpath to handle mixed slashes on Windows
        file_abs_path = os.path.normpath(os.path.abspath(path))
        root_norm_path = os.path.normpath(root)

        file_rel_path = os.path.relpath(file_abs_path, root_norm_path)

        p = subprocess.run(
            ["git", "diff", "--staged", "--", file_rel_path],
            capture_output=True,
            text=True,
            cwd=root,
        )
        if p.returncode != 0:
            return None
        return p.stdout if p.stdout else None
    except Exception as e:
        print(f"Error getting git diff: {e}")
        return None


def get_code_to_review(path: str) -> Tuple[str, str]:
    """
    Gets the code to be reviewed.
    Prefers the staged diff, falls back to the full file.
    Returns (code_content, review_type_string)
    """
    if diff_content := get_staged_diff(path):
        print("Found staged changes. Reviewing diff...")
        return diff_content, "Git Diff"
    else:
        print("No staged changes found. Reviewing entire file...")
        with open(path, "r", encoding="utf-8") as f:
            return f.read(), "Full File"


def call_local_llm(
    prompt: str,
    api_url: str,
    model_name: str,
) -> str:
    """Calls the GPT4All API server, with robust timeouts and retries."""
    print(f"Connecting to GPT4All API at {api_url}...")

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "stream": False,
    }

    print(f"Requesting model: {model_name}")

    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=(500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    timeout = (10, 300)  # 5-minute read timeout

    # --- TIMER START ---
    start_time = time.monotonic()
    print("Waiting for LLM response...")
    # ---

    try:
        r = session.post(api_url, json=payload, timeout=timeout)

        # --- TIMER END AND PRINT ---
        end_time = time.monotonic()
        duration = end_time - start_time
        print(f"LLM thinking time: {duration:.2f} seconds")
        # ---

        r.raise_for_status()
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        return content.strip()

    except requests.exceptions.HTTPError as e:
        print(
            f"API returned HTTP {e.response.status_code}. Response: {e.response.text}"
        )
        return f"Error: API request failed. {e.response.text}"
    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        return "Error: Failed to connect to API. Is GPT4All running?"
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
        print(
            f"Error parsing API response: {e}. Full response: {getattr(r, 'text', 'N/A')}"
        )
        return "Error: Could not parse the response from the model."


def build_text_prompt(
    filename: str,
    code: str,
    static_findings: List[str],
    review_type: str,
    custom_guidelines: str,
) -> str:
    """
    Builds a simple text-based prompt for the LLM.
    """
    findings_str = (
        "\n".join(f"- {s}" for s in static_findings) if static_findings else "None"
    )

    prompt = f"""
You are an expert Python code reviewer.

**Review Request:**
- **File:** {filename}
- **Review Type:** {review_type}
- **Custom Guidelines:** {custom_guidelines}
- **Static Findings:** {findings_str}

**Code to Review:**
---
{code}
---

**Your Task:**
1.  First, provide a critical analysis of the "Static Findings."
2.  Second, try to find any new logical bugs (like mutable default arguments)
    that the static analysis *missed*.
3.  Respond with a concise, human-readable review. Do not use JSON.

**AI Review:**
"""
    return textwrap.dedent(prompt)


def print_llm_review(llm_response: str):
    """
    Prints the raw, plain-text review from the LLM.
    """
    print("\n--- AI Code Review ---")

    # If the API call failed, the response will start with "Error:"
    if llm_response.startswith("Error:"):
        print(llm_response)
    else:
        # Just print the raw text, it's already in a readable format.
        print(llm_response)


def main(args):
    if not os.path.exists(args.file_path):
        print(f"File not found: {args.file_path}")
        return

    code_to_review, review_type = get_code_to_review(args.file_path)

    with open(args.file_path, "r", encoding="utf-8") as f:
        full_code = f.read()

    # --- NEW ROBUST LOGIC ---
    print("\n--- Static Analysis Findings ---")
    static_issues = get_static_findings(args.file_path, full_code)
    if static_issues:
        for issue in static_issues:
            print(f"- {issue}")
    else:
        print("✅ No static issues found.")
    # --- END NEW LOGIC ---

    # Build the new text-based prompt
    prompt = build_text_prompt(
        os.path.basename(args.file_path),
        code_to_review,
        static_issues,
        review_type,
        args.rules,  # We still pass the custom guidelines
    )

    llm_response = call_local_llm(prompt, api_url=args.api_url, model_name=args.model)

    if llm_response:
        # Call the new, simple print function
        print_llm_review(llm_response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform an AI-powered code review.")

    parser.add_argument("file_path", help="The path to the Python file to review.")

    parser.add_argument(
        "--api_url",
        default="http://127.0.0.1:4891/v1/chat/completions",
        help="The API endpoint for the local LLM.",
    )

    parser.add_argument(
        "--model",
        default="Phi-3 Mini Instruct",
        help="The name of the model to use. Defaults to 'Phi-3 Mini Instruct'.",
    )

    parser.add_argument(
        "--rules",
        default="Follow standard PEP8 guidelines.",  # A default rule
        help="A string of custom coding guidelines to enforce.",
    )

    args = parser.parse_args()
    main(args)
