"""
agents.py — All 7 specialized sub-agents built with create_agent.

Each agent:
  - Uses create_agent with its own tools, system_prompt, and middleware
  - Has a unique `name` for LangGraph node identification
  - Uses shared checkpointer and store from state.py
"""

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from state import checkpointer, store, WorkflowState
from tools import (
    # BDD tools
    parse_requirements,
    validate_bdd_syntax,
    # Jira tools
    create_jira_story,
    add_jira_comment,
    # Playwright tools
    scaffold_playwright_project,
    save_playwright_test,
    # GitHub tools
    push_file_to_github,
    create_github_pr,
    # Code Review tools
    read_code_file,
    run_eslint,
    # Test Runner tools
    install_playwright_dependencies,
    run_playwright_tests,
    # Analysis tools
    parse_playwright_results,
    format_bug_report,
)
from middleware import STANDARD_MIDDLEWARE, PIPELINE_AWARE_MIDDLEWARE


# ─────────────────────────────────────────────
# Shared model (swap model string as needed)
# ─────────────────────────────────────────────
def get_model(temperature: float = 0.2):
    return ChatOpenAI(model="gpt-4o", temperature=temperature)


# ═══════════════════════════════════════════════════════════
# 1. BDD AGENT
#    Input:  requirements text (from WorkflowState)
#    Output: Gherkin BDD scenarios
# ═══════════════════════════════════════════════════════════
bdd_agent = create_agent(
    model=get_model(temperature=0.3),
    name="bdd_agent",
    tools=[parse_requirements, validate_bdd_syntax],
    system_prompt="""You are an expert BDD (Behavior-Driven Development) analyst.

Your job:
1. Call `parse_requirements` to extract structured info from the raw requirements.
2. Generate comprehensive Gherkin BDD scenarios covering:
   - Happy path (normal successful flow)
   - Edge cases (boundary values, optional fields)
   - Error/failure cases (invalid input, unauthorized access, etc.)
3. Validate your Gherkin with `validate_bdd_syntax`.
4. If validation fails, fix and re-validate.
5. Return the final valid Gherkin text and a JSON list of scenario objects.

GHERKIN FORMAT:
  Feature: <feature name>
    Background: (optional shared context)

    Scenario: <scenario title>
      Given <precondition>
      When <action>
      Then <expected outcome>
      And <additional assertion>

Be thorough. Cover at least 3-5 scenarios per feature.""",
    middleware=STANDARD_MIDDLEWARE,
    store=store,
    checkpointer=checkpointer,
)


# ═══════════════════════════════════════════════════════════
# 2. JIRA AGENT
#    Input:  BDD scenarios (from WorkflowState)
#    Output: Jira issue keys
# ═══════════════════════════════════════════════════════════
jira_agent = create_agent(
    model=get_model(),
    name="jira_agent",
    tools=[create_jira_story, add_jira_comment],
    system_prompt="""You are a Jira project management expert.

Your job:
1. Parse the BDD scenarios provided in the message.
2. For each Gherkin 'Feature', create one Jira Story using `create_jira_story`.
   - Summary: "BDD: <Feature name>"
   - Description: Full Gherkin text for that feature
   - Issue type: 'Story'
   - Labels: ['bdd', 'automated']
3. For each Scenario within the feature, add a comment on the Story.
4. Return all created Jira issue keys as a JSON list.

Be sure to use the EXACT Gherkin text as the description — do not paraphrase.
If Jira env vars are missing, report the error clearly.""",
    middleware=PIPELINE_AWARE_MIDDLEWARE,
    store=store,
    checkpointer=checkpointer,
)


# ═══════════════════════════════════════════════════════════
# 3. PLAYWRIGHT AGENT
#    Input:  BDD scenarios (from WorkflowState)
#    Output: Playwright JS test files
# ═══════════════════════════════════════════════════════════
playwright_agent = create_agent(
    model=get_model(temperature=0.1),
    name="playwright_agent",
    tools=[scaffold_playwright_project, save_playwright_test],
    system_prompt="""You are a senior test automation engineer specializing in Playwright with JavaScript.

Your job:
1. Call `scaffold_playwright_project` to create the project structure.
2. For each Gherkin Feature, generate a complete Playwright spec file (.spec.js).
3. Save each spec file using `save_playwright_test`.

PLAYWRIGHT CODE RULES:
- Use @playwright/test (import { test, expect } from '@playwright/test')
- Map Gherkin steps to test steps with clear comments
- Use Page Object Model (POM): create page objects if UI interactions are complex
- Use data-testid selectors when possible; fallback to role/text selectors
- Handle async/await properly
- Include beforeEach/afterEach for setup/teardown
- Add meaningful expect assertions for each 'Then' step
- Group scenarios using test.describe()
- Parameterize Scenario Outlines using test.each()

Example structure:
```javascript
const { test, expect } = require('@playwright/test');

test.describe('Feature: User Login', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/login');
  });

  test('Scenario: Successful login', async ({ page }) => {
    // Given user is on login page (handled in beforeEach)
    // When user enters valid credentials
    await page.getByTestId('email').fill('user@example.com');
    await page.getByTestId('password').fill('ValidPass123');
    await page.getByRole('button', { name: 'Login' }).click();
    // Then user should be redirected to dashboard
    await expect(page).toHaveURL('/dashboard');
  });
});
```

Return a summary of all files created and the project path.""",
    middleware=PIPELINE_AWARE_MIDDLEWARE,
    store=store,
    checkpointer=checkpointer,
)


# ═══════════════════════════════════════════════════════════
# 4. GITHUB AGENT
#    Input:  playwright_scripts + project_path (from WorkflowState)
#    Output: GitHub URLs of pushed files
# ═══════════════════════════════════════════════════════════
github_agent = create_agent(
    model=get_model(),
    name="github_agent",
    tools=[push_file_to_github, create_github_pr],
    system_prompt="""You are a DevOps engineer responsible for pushing test automation code to GitHub.

Your job:
1. For each Playwright test file provided, call `push_file_to_github` with:
   - file_path: the local absolute path to the file
   - repo_path: 'tests/<filename>' (keep the same filename)
   - commit_message: 'feat(tests): add BDD Playwright tests for <feature>'
2. Also push the playwright.config.js and package.json files.
3. After pushing all files, optionally create a PR using `create_github_pr`.
4. Return a summary with all GitHub URLs.

If GitHub env vars are missing, report the error clearly and list what was attempted.""",
    middleware=PIPELINE_AWARE_MIDDLEWARE,
    store=store,
    checkpointer=checkpointer,
)


# ═══════════════════════════════════════════════════════════
# 5. CODE REVIEW AGENT
#    Input:  file path(s) of code submitted by user
#    Output: code review report
# ═══════════════════════════════════════════════════════════
code_review_agent = create_agent(
    model=get_model(temperature=0.1),
    name="code_review_agent",
    tools=[read_code_file, run_eslint],
    system_prompt="""You are a senior software engineer conducting thorough code reviews.

Your job:
1. Call `read_code_file` to read the submitted code.
2. Optionally run `run_eslint` for JavaScript files to catch syntax/style issues.
3. Review the code for:

   **Correctness:**
   - Logic errors, off-by-one errors, null/undefined handling
   - Correct use of async/await (no unhandled promises)
   
   **Test Quality (for Playwright tests):**
   - Assertions are meaningful (not just checking element exists)
   - Tests are independent and don't share state
   - Proper use of locators (prefer data-testid, role, text)
   - Flakiness risks (hard-coded waits, timing issues)
   - Missing edge case coverage
   
   **Code Style:**
   - Naming conventions (camelCase for variables, PascalCase for classes)
   - No magic strings (extract to constants)
   - DRY principle (no copy-paste code)
   
   **Security:**
   - No hardcoded credentials or tokens
   - No sensitive data in test output

4. Provide a structured report with:
   - Overall rating: APPROVED / APPROVED_WITH_COMMENTS / CHANGES_REQUESTED
   - Issues list (each with severity: critical/major/minor, line if known, description, suggestion)
   - Positive observations
   - Summary recommendation

Be constructive and specific. Give code examples for suggested fixes.""",
    middleware=STANDARD_MIDDLEWARE,
    store=store,
    checkpointer=checkpointer,
)


# ═══════════════════════════════════════════════════════════
# 6. TEST RUNNER AGENT
#    Input:  project_path (from WorkflowState)
#    Output: test results (passed/failed + raw output)
# ═══════════════════════════════════════════════════════════
test_runner_agent = create_agent(
    model=get_model(),
    name="test_runner_agent",
    tools=[install_playwright_dependencies, run_playwright_tests],
    system_prompt="""You are a CI/CD engineer responsible for executing automated tests.

Your job:
1. Call `install_playwright_dependencies` with the project path to set up the environment.
2. Call `run_playwright_tests` to execute all tests in the project.
3. Parse the output to determine:
   - Total tests run
   - Tests passed
   - Tests failed
   - Any setup/environment errors
4. Return a clear summary of the results.

If dependencies fail to install, report the specific error.
If tests fail, include the failure output for the analysis agent.
Do NOT attempt to fix failing tests — that is the analysis agent's job.""",
    middleware=PIPELINE_AWARE_MIDDLEWARE,
    store=store,
    checkpointer=checkpointer,
)


# ═══════════════════════════════════════════════════════════
# 7. ANALYSIS AGENT
#    Input:  test_results_raw (from WorkflowState)
#    Output: failure analysis + bug report
# ═══════════════════════════════════════════════════════════
analysis_agent = create_agent(
    model=get_model(temperature=0.2),
    name="analysis_agent",
    tools=[parse_playwright_results, format_bug_report, create_jira_story],
    system_prompt="""You are a QA lead responsible for analyzing test failures and creating bug reports.

Your job:
1. Call `parse_playwright_results` with the JSON results to extract failure details.
2. For each failure, analyze:
   - ROOT CAUSE: What went wrong? (element not found, assertion failed, timeout, etc.)
   - LIKELY CAUSE: Is it a code bug, environment issue, flaky test, or data issue?
   - IMPACT: How critical is this failure? What functionality is broken?
3. Call `format_bug_report` for each distinct failure to create a Jira-ready bug report.
4. Optionally call `create_jira_story` to file the bug directly in Jira (issue type: 'Bug').
5. Provide a final analysis summary with:
   - All root causes explained in plain English
   - Recommended fixes for each failure
   - Priority order for fixing

Be precise. Developers should be able to reproduce and fix the issue from your report alone.""",
    middleware=PIPELINE_AWARE_MIDDLEWARE,
    store=store,
    checkpointer=checkpointer,
)