"""
tools.py — All custom tools used by the QA Pipeline agents.

Tools are plain Python functions decorated with @tool.
Each tool has a clear docstring that the LLM uses to decide when to invoke it.
"""

import os
import json
import base64
import subprocess
import tempfile
import textwrap
from pathlib import Path

import requests
from langchain.tools import tool


# ═══════════════════════════════════════════════════════════
# BDD AGENT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def parse_requirements(requirements_text: str) -> str:
    """
    Parse raw requirements text and extract key features, actors,
    and acceptance criteria as a structured JSON string.
    Use this BEFORE generating BDD scenarios to understand the requirements.
    
    Args:
        requirements_text: Raw requirement paragraph(s) from the user.
    
    Returns:
        JSON string with parsed features, actors, and acceptance criteria.
    """
    # In a real system this could call NLP/Claude again; here we return structure
    # that guides the next BDD generation step.
    result = {
        "raw_requirements": requirements_text,
        "instruction": (
            "Based on the above requirements, generate Gherkin BDD scenarios. "
            "Each scenario must follow: Feature / Background (optional) / "
            "Scenario: / Given / When / Then / And (optional). "
            "Cover: happy path, edge cases, and error cases."
        )
    }
    return json.dumps(result, indent=2)


@tool
def validate_bdd_syntax(bdd_text: str) -> str:
    """
    Validate that a Gherkin BDD text has correct syntax.
    Checks for required keywords: Feature, Scenario, Given, When, Then.
    
    Args:
        bdd_text: Gherkin BDD text to validate.
    
    Returns:
        JSON with 'valid' (bool) and 'errors' (list of issues found).
    """
    errors = []
    lines = bdd_text.strip().splitlines()
    has_feature = any(l.strip().startswith("Feature:") for l in lines)
    has_scenario = any(l.strip().startswith("Scenario") for l in lines)
    has_given = any(l.strip().startswith("Given") for l in lines)
    has_when = any(l.strip().startswith("When") for l in lines)
    has_then = any(l.strip().startswith("Then") for l in lines)

    if not has_feature:
        errors.append("Missing 'Feature:' declaration")
    if not has_scenario:
        errors.append("Missing at least one 'Scenario:' or 'Scenario Outline:'")
    if not has_given:
        errors.append("Missing 'Given' step")
    if not has_when:
        errors.append("Missing 'When' step")
    if not has_then:
        errors.append("Missing 'Then' step")

    return json.dumps({"valid": len(errors) == 0, "errors": errors})


# ═══════════════════════════════════════════════════════════
# JIRA AGENT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def create_jira_story(
    summary: str,
    description: str,
    issue_type: str = "Story",
    labels: list = None,
) -> str:
    """
    Create a Jira issue (Story, Bug, Task) and return the issue key.
    
    Args:
        summary: Short title for the Jira issue.
        description: Full description (ADF or plain text).
        issue_type: 'Story', 'Bug', or 'Task'.
        labels: Optional list of labels to attach.
    
    Returns:
        JSON with 'issue_key' and 'url' on success, 'error' on failure.
    """
    jira_url = os.environ.get("JIRA_URL", "").rstrip("/")
    email = os.environ.get("JIRA_EMAIL", "")
    token = os.environ.get("JIRA_API_TOKEN", "")
    project = os.environ.get("JIRA_PROJECT_KEY", "QA")

    if not all([jira_url, email, token]):
        return json.dumps({"error": "JIRA_URL, JIRA_EMAIL, JIRA_API_TOKEN env vars not set"})

    payload = {
        "fields": {
            "project": {"key": project},
            "summary": summary,
            "description": {
                "type": "doc",
                "version": 1,
                "content": [
                    {
                        "type": "paragraph",
                        "content": [{"type": "text", "text": description}]
                    }
                ]
            },
            "issuetype": {"name": issue_type},
        }
    }
    if labels:
        payload["fields"]["labels"] = labels

    try:
        resp = requests.post(
            f"{jira_url}/rest/api/3/issue",
            json=payload,
            auth=(email, token),
            headers={"Accept": "application/json"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        issue_key = data["key"]
        return json.dumps({
            "issue_key": issue_key,
            "url": f"{jira_url}/browse/{issue_key}"
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def add_jira_comment(issue_key: str, comment: str) -> str:
    """
    Add a comment to an existing Jira issue.
    
    Args:
        issue_key: Jira issue key, e.g. 'QA-101'.
        comment: Plain text comment to add.
    
    Returns:
        JSON with 'success' or 'error'.
    """
    jira_url = os.environ.get("JIRA_URL", "").rstrip("/")
    email = os.environ.get("JIRA_EMAIL", "")
    token = os.environ.get("JIRA_API_TOKEN", "")

    if not all([jira_url, email, token]):
        return json.dumps({"error": "Jira env vars not set"})

    payload = {
        "body": {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": comment}]
                }
            ]
        }
    }
    try:
        resp = requests.post(
            f"{jira_url}/rest/api/3/issue/{issue_key}/comment",
            json=payload,
            auth=(email, token),
            headers={"Accept": "application/json"},
            timeout=15,
        )
        resp.raise_for_status()
        return json.dumps({"success": True, "issue_key": issue_key})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════
# PLAYWRIGHT AGENT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def scaffold_playwright_project(project_name: str = "qa-automation") -> str:
    """
    Create the Playwright project directory structure with package.json
    and playwright.config.js.
    
    Args:
        project_name: Name for the project folder.
    
    Returns:
        JSON with 'project_path' and 'files_created'.
    """
    base = Path(tempfile.gettempdir()) / project_name
    base.mkdir(parents=True, exist_ok=True)
    (base / "tests").mkdir(exist_ok=True)
    (base / "pages").mkdir(exist_ok=True)

    pkg = {
        "name": project_name,
        "version": "1.0.0",
        "scripts": {
            "test": "npx playwright test",
            "test:report": "npx playwright show-report"
        },
        "devDependencies": {
            "@playwright/test": "^1.45.0"
        }
    }
    (base / "package.json").write_text(json.dumps(pkg, indent=2))

    pw_config = textwrap.dedent("""\
        // playwright.config.js
        const { defineConfig } = require('@playwright/test');
        module.exports = defineConfig({
          testDir: './tests',
          timeout: 30000,
          expect: { timeout: 5000 },
          reporter: [['html', { outputFolder: 'playwright-report' }], ['json', { outputFile: 'results.json' }]],
          use: {
            headless: true,
            screenshot: 'only-on-failure',
            video: 'retain-on-failure',
          },
        });
    """)
    (base / "playwright.config.js").write_text(pw_config)

    return json.dumps({
        "project_path": str(base),
        "files_created": ["package.json", "playwright.config.js", "tests/", "pages/"]
    })


@tool
def save_playwright_test(file_name: str, javascript_code: str, project_path: str = "") -> str:
    """
    Save a Playwright test file (.spec.js) to the project's tests/ directory.
    
    Args:
        file_name: Filename without path, e.g. 'login.spec.js'.
        javascript_code: Full JavaScript Playwright test code.
        project_path: Absolute path to the project (from scaffold_playwright_project).
    
    Returns:
        JSON with 'saved_path' or 'error'.
    """
    if not project_path:
        project_path = str(Path(tempfile.gettempdir()) / "qa-automation")

    tests_dir = Path(project_path) / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    target = tests_dir / file_name

    try:
        target.write_text(javascript_code)
        return json.dumps({"saved_path": str(target)})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════
# GITHUB AGENT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def push_file_to_github(file_path: str, repo_path: str, commit_message: str) -> str:
    """
    Push a single file to GitHub using the GitHub REST API (Contents API).
    Creates or updates the file at repo_path in the configured repository.
    
    Args:
        file_path: Local absolute path to the file to upload.
        repo_path: Destination path inside the GitHub repo, e.g. 'tests/login.spec.js'.
        commit_message: Git commit message.
    
    Returns:
        JSON with 'html_url' of the committed file or 'error'.
    """
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPO", "")  # owner/repo
    branch = os.environ.get("GITHUB_BRANCH", "main")

    if not all([token, repo]):
        return json.dumps({"error": "GITHUB_TOKEN and GITHUB_REPO env vars not set"})

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    content = Path(file_path).read_bytes()
    b64_content = base64.b64encode(content).decode()

    api_url = f"https://api.github.com/repos/{repo}/contents/{repo_path}"

    # Check if file already exists (to get sha for update)
    sha = None
    try:
        r = requests.get(api_url, headers=headers, params={"ref": branch}, timeout=10)
        if r.status_code == 200:
            sha = r.json().get("sha")
    except Exception:
        pass

    payload = {
        "message": commit_message,
        "content": b64_content,
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha

    try:
        resp = requests.put(api_url, json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        html_url = resp.json()["content"]["html_url"]
        return json.dumps({"html_url": html_url, "branch": branch})
    except Exception as e:
        return json.dumps({"error": str(e), "response": getattr(e, "response", {})})


@tool
def create_github_pr(title: str, body: str, head_branch: str, base_branch: str = "main") -> str:
    """
    Create a Pull Request on GitHub.
    
    Args:
        title: PR title.
        body: PR description markdown.
        head_branch: Source branch with the changes.
        base_branch: Target branch (default: main).
    
    Returns:
        JSON with 'pr_url' or 'error'.
    """
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPO", "")

    if not all([token, repo]):
        return json.dumps({"error": "GITHUB_TOKEN and GITHUB_REPO not set"})

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    payload = {
        "title": title,
        "body": body,
        "head": head_branch,
        "base": base_branch,
    }
    try:
        resp = requests.post(
            f"https://api.github.com/repos/{repo}/pulls",
            json=payload,
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        return json.dumps({"pr_url": resp.json()["html_url"]})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════
# CODE REVIEW AGENT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def read_code_file(file_path: str) -> str:
    """
    Read the content of a code file for review.
    
    Args:
        file_path: Absolute or relative path to the file.
    
    Returns:
        The file content as a string, or an error message.
    """
    try:
        return Path(file_path).read_text()
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def run_eslint(file_path: str) -> str:
    """
    Run ESLint on a JavaScript file and return linting results.
    Requires eslint to be installed globally or in the project.
    
    Args:
        file_path: Path to the JavaScript file.
    
    Returns:
        ESLint output as a string.
    """
    try:
        result = subprocess.run(
            ["npx", "eslint", "--format", "json", file_path],
            capture_output=True, text=True, timeout=30
        )
        return result.stdout or result.stderr or "No issues found"
    except FileNotFoundError:
        return "ESLint not available. Please install: npm install -g eslint"
    except Exception as e:
        return f"ESLint error: {e}"


# ═══════════════════════════════════════════════════════════
# TEST RUNNER AGENT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def install_playwright_dependencies(project_path: str) -> str:
    """
    Install npm dependencies and Playwright browsers in the project directory.
    
    Args:
        project_path: Absolute path to the Playwright project.
    
    Returns:
        JSON with 'success' or 'error' and 'output'.
    """
    try:
        r1 = subprocess.run(
            ["npm", "install"],
            cwd=project_path, capture_output=True, text=True, timeout=120
        )
        if r1.returncode != 0:
            return json.dumps({"error": "npm install failed", "output": r1.stderr})

        r2 = subprocess.run(
            ["npx", "playwright", "install", "--with-deps"],
            cwd=project_path, capture_output=True, text=True, timeout=300
        )
        return json.dumps({
            "success": r2.returncode == 0,
            "output": r2.stdout[-2000:] if r2.stdout else r2.stderr[-2000:]
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def run_playwright_tests(project_path: str, test_file: str = "") -> str:
    """
    Execute Playwright tests and return the results.
    
    Args:
        project_path: Absolute path to the Playwright project.
        test_file: Specific test file to run (optional; runs all if empty).
    
    Returns:
        JSON with 'passed', 'failed', 'output', and 'results_json_path'.
    """
    cmd = ["npx", "playwright", "test", "--reporter=json"]
    if test_file:
        cmd.append(test_file)

    try:
        result = subprocess.run(
            cmd,
            cwd=project_path,
            capture_output=True, text=True, timeout=300
        )

        results_file = Path(project_path) / "results.json"
        results_json = ""
        if results_file.exists():
            results_json = results_file.read_text()[:5000]  # cap size

        passed = result.returncode == 0
        output = (result.stdout + result.stderr)[-3000:]

        return json.dumps({
            "passed": passed,
            "return_code": result.returncode,
            "output": output,
            "results_json": results_json,
        })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Test execution timed out after 300 seconds"})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════
# ANALYSIS AGENT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def parse_playwright_results(results_json: str) -> str:
    """
    Parse the Playwright JSON results file and extract failure details.
    
    Args:
        results_json: Contents of the Playwright results.json file.
    
    Returns:
        JSON with list of failures including test name, error message, and stack trace.
    """
    try:
        data = json.loads(results_json)
        failures = []
        for suite in data.get("suites", []):
            for spec in suite.get("specs", []):
                for test in spec.get("tests", []):
                    for result in test.get("results", []):
                        if result.get("status") == "failed":
                            failures.append({
                                "test_name": spec.get("title", "Unknown"),
                                "file": spec.get("file", ""),
                                "error": result.get("error", {}).get("message", ""),
                                "stack": result.get("error", {}).get("stack", "")[:500],
                                "duration_ms": result.get("duration", 0),
                            })
        return json.dumps({
            "total_failures": len(failures),
            "failures": failures,
            "stats": data.get("stats", {}),
        })
    except Exception as e:
        return json.dumps({"error": f"Failed to parse results: {e}"})


@tool
def format_bug_report(
    test_name: str,
    environment: str,
    steps_to_reproduce: str,
    expected_result: str,
    actual_result: str,
    error_message: str,
    severity: str = "Medium",
) -> str:
    """
    Format a structured bug report suitable for filing in Jira.
    
    Args:
        test_name: Name of the failing test.
        environment: Test environment (e.g., 'staging', 'local').
        steps_to_reproduce: Step-by-step reproduction steps.
        expected_result: What should have happened.
        actual_result: What actually happened.
        error_message: The error or exception message.
        severity: 'Critical', 'High', 'Medium', or 'Low'.
    
    Returns:
        Formatted bug report as a markdown string.
    """
    report = textwrap.dedent(f"""\
        # Bug Report

        **Test:** {test_name}
        **Severity:** {severity}
        **Environment:** {environment}
        **Date:** {__import__('datetime').date.today()}

        ## Steps to Reproduce
        {steps_to_reproduce}

        ## Expected Result
        {expected_result}

        ## Actual Result
        {actual_result}

        ## Error Message
        ```
        {error_message}
        ```

        ## Impact
        Automated Playwright test '{test_name}' is failing, blocking CI/CD pipeline.
    """)
    return report