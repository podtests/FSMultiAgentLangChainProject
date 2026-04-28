# QA Pipeline - Multi-Agent System

Built with LangChain `create_agent` (latest API), LangGraph checkpointers, and InMemoryStore.

## Architecture

```
User → Supervisor Agent
         ├── BDD Agent          (requirements → Gherkin)
         ├── Jira Agent         (BDD → Jira tickets)
         ├── Playwright Agent   (BDD → JS test code)
         ├── GitHub Agent       (push scripts to GitHub)
         ├── Code Review Agent  (review submitted code)
         ├── Test Runner Agent  (execute Playwright tests)
         └── Analysis Agent     (analyze failures + bug report)
```

## Setup

```bash
pip install langchain langgraph langchain-openai langchain-anthropic
```

### .env
```
OPENAI_API_KEY=...
JIRA_URL=https://yourorg.atlassian.net
JIRA_EMAIL=you@yourorg.com
JIRA_API_TOKEN=...
JIRA_PROJECT_KEY=QA
GITHUB_TOKEN=ghp_...
GITHUB_REPO=owner/repo
GITHUB_BRANCH=main
```

## Usage

```python
from main import run_pipeline

run_pipeline("User registers with email and password. System validates email format...")
```