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


def build_json_prompt(
    filename: str, code: str, static_findings: List[str], review_type: str
) -> str:
    """
    Builds the structured prompt for the LLM, requesting JSON output.
    This version re-prioritizes the tasks to find new bugs first.
    """
    findings_str = (
        "\n".join(f"- {s}" for s in static_findings) if static_findings else "None"
    )

    prompt = f"""
You are an expert Python code reviewer. Your ONLY output MUST be a strict JSON array.
Do not write any text, markdown, or comments before or after the JSON array.

**JSON Rules:**
- All strings must be in double quotes.
- Newlines inside strings must be escaped (e.g., "line one\\nline two").
- **No comments (// or #) are allowed.**

**Review Request:**
- **File:** {filename}
- **Review Type:** {review_type}
- **Static Findings:** {findings_str}

**Code to Review:**
---
{code}
---

**Your Task (Order is important):**
1.  **CRITICAL:** First, perform your own independent analysis of the "Code to Review"
    to find logical bugs, security flaws, or Python pitfalls (like mutable default
    arguments) that the "Static Findings" list *missed*.
2.  **SECOND:** Review the items in the "Static Findings" list and provide
    recommendations for them.
3.  If no issues are found, return an empty array [].

**JSON Output Format:**
[
  {{
    "line_number": <int>,
    "finding_type": "<Bug | Readability | Security | Logic>",
    "recommendation": "Your clear explanation of the issue and *why* it's a problem.",
    "effort_to_fix": "<Low | Medium | High>"
  }}
]

JSON Array:
"""
    return textwrap.dedent(prompt)


def parse_and_print_review(llm_response: str, file_path: str):
    """
    Tries to parse the LLM response as JSON and print a structured report.
    Falls back to printing the raw text if parsing fails.
    """
    print("\n--- AI Code Review ---\n")
    try:
        # Clean the response in case the LLM wrapped it in markdown
        if llm_response.startswith("```json"):
            llm_response = llm_response.split("```json", 1)[1].rsplit("```", 1)[0]

        # Trim whitespace
        llm_response = llm_response.strip()

        findings = json.loads(llm_response)

        if not findings:
            print("✅ No issues found by AI reviewer.")
            return

        print(f"Found {len(findings)} potential issues:")
        for i, item in enumerate(findings, 1):
            print(f"\n--- Finding {i} ---")
            print(f"  File: {file_path} (Line: {item.get('line_number', 'N/A')})")
            print(f"  Type: {item.get('finding_type', 'N/A')}")
            print(f"  Effort: {item.get('effort_to_fix', 'N/A')}")
            print("\n  Recommendation:")
            print(textwrap.indent(item.get("recommendation", "None"), "    "))

            # --- "Suggested Fix" section is now removed ---

    except json.JSONDecodeError as e:
        print(f"Could not parse JSON response: {e}")
        print("Showing raw output from LLM:")
        print(llm_response)
    except Exception as e:
        print(f"An error occurred while printing the review: {e}")
        print("\nRaw LLM Output:\n", llm_response)


def main(args):
    if not os.path.exists(args.file_path):
        print(f"File not found: {args.file_path}")
        return

    # 1. Get the code for the LLM (prefer diff, fallback to full file)
    code_to_review, review_type = get_code_to_review(args.file_path)

    # 2. Run static checks on the *full file* for context
    with open(args.file_path, "r", encoding="utf-8") as f:
        full_code = f.read()
    static_issues = get_static_findings(args.file_path, full_code)

    # 3. Build the new JSON-focused prompt
    prompt = build_json_prompt(
        os.path.basename(args.file_path), code_to_review, static_issues, review_type
    )

    # 4. Call the LLM
    llm_response = call_local_llm(prompt, api_url=args.api_url, model_name=args.model)

    # 5. Parse and print the structured review
    if llm_response:
        parse_and_print_review(llm_response, args.file_path)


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

    args = parser.parse_args()
    main(args)
