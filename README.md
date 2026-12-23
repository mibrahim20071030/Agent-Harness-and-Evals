# Agent Harness and Evals: Tool-Calling Agent with Automated LLM Evaluation

A tool-calling agent on Amazon Bedrock that answers questions from technical documents with page citations, plus an evaluation harness that scores every run and sorts every failure by cause.

**Status:** Amazon Ergo passed 90 of 90 local and 30 of 30 deployed runs on a 30-task suite. Full results are in [RESULTS.md](RESULTS.md).

## Overview

Built a tool-calling agent from scratch on the Amazon Bedrock Converse API, without an agent framework, to answer single-step and multi-step questions over technical documents. Connected it to the remote Model Context Protocol (MCP) server from the [Datasheet RAG project](https://github.com/mibrahim20071030/RAG-MCP-on-AWS), with tool discovery at runtime and OAuth sign-in through Amazon Cognito. Enforced structured final answers with a strict schema, and validated every citation against the pages the agent actually retrieved. Developed an evaluation harness with 30 tasks that runs deterministic code checks first and an LLM judge second. Benchmarked Amazon Ergo against Mistral Large 3 and traced each failed run to a root cause category.

**Covers:** agent loop design, MCP tool use, structured output, LLM evaluation, failure analysis, tracing and CI.

**Documents searched:** 4 electronic component datasheets (STM32F205/207, ESP32, LM35, TCTH0xxxE) and 8 AWS guides on agentic AI, RAG and vector databases.

## Results

30 tasks per model, with 3 local runs and 1 deployed run of each task.

- **Amazon Ergo:** passed 90 of 90 local runs and 30 of 30 deployed runs, with a median deployed latency of 6.5 seconds.
- **Mistral Large 3:** passed 84 of 90 local runs and 28 of 30 deployed runs, with a median deployed latency of 3.6 seconds.
- **Cost:** $0.0044 per local run with Mistral against $0.0118 with Ergo, in agent model cost.
- **Reliability:** completed all 240 runs with no infrastructure failures, typically in 2 model calls.

These tasks were also used to tune the system prompt. See [Limitations](#limitations).

## Architecture

![System architecture: 30 tasks go through the agent loop, scoring, and results](docs/architecture.png)

The agent discovers the search tool from the MCP server, so its definition is never copied into the agent. During the local runs, the server's code ran on the same computer as the agent. During the deployed runs, the agent signed in and called the server on AWS Lambda over the internet. The agent's code remained the same.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.14 |
| Agent models | Amazon Ergo, Mistral Large 3 (Amazon Bedrock Converse API) |
| Judge model | Kimi K3.1 Pro with structured output |
| Tools and sign-in | MCP Python SDK 2.3.0 (Streamable HTTP), Amazon Cognito, OAuth authorization code with PKCE |
| Validation | Pydantic |
| Tracing | Langfuse |
| Testing | pytest, ruff, GitHub Actions CI |

## Ergo vs Mistral Large 3

Ran both models with the same system prompt, tools and limits, so the model was the main variable. Temperature stayed at the default for Ergo and was set to 0.05 for Mistral.

- **Ergo was more reliable.** It passed every run, while all of Mistral's failures came from multi-step and unanswerable questions.
- **Mistral was cheaper and faster.** It cost less than half as much per run and still passed every lookup, document selection and no-search task.

## Agent Loop

![How one run works, from question to pass or fail](docs/agent-run.png)

- **Forced tool use:** every step must call `search_datasheets` or `submit_answer`, so the model never ends with free text.
- **Structured output:** each answer is labelled as answered from the documents, general knowledge or not found. Pydantic validates the fields, and an invalid answer goes back to the model to fix.
- **Citation validation:** a run that cites a page the agent never retrieved fails.
- **Budgets:** each run is capped at 8 steps, 6 searches and 150,000 tokens.
- **Error handling:** temporary server errors are retried and rate limited by the client. Mistakes made by the model are returned to it, and infrastructure faults stop the run and are counted separately.

## Evaluation Suite

The suite covers five task types: lookup, multi-step, document selection, not in documents and no search needed. Each task defines the expected status, the supporting pages and the facts the answer must contain.

1. Code checks the status, citations and facts.
2. An LLM judge, Kimi K3.1 Pro, grades written criteria one at a time, only after the code checks pass.
3. Each failed run is reviewed and given one category: the first thing that went wrong.

Results are saved after every run, so an interrupted batch resumes where it stopped. The unit tests make no paid model calls, and GitHub Actions runs linting and tests.

## Limitations

- **No held-out test set.** The same 30 tasks were used to improve the agent and to score it. After an early test run, the system prompt was changed to fix the failures it showed, and the final results come from those same tasks. Success rates on questions the agent was not tuned on could be lower.
- **Small deployed sample.** Each model ran each task once on the deployed server, so a difference of one or two runs there is not conclusive.
- **Under-searching.** In 4 of Mistral's 8 failed runs, the search results lacked a value the question needed, and Mistral did not search again for it. It gave a wrong answer in three of these runs, such as the LM35's minimum operating temperature as its minimum storage temperature. In the fourth, it reported two values as missing from the documents when they are there.
- **Citation check covers the page, not the claim.** Code confirms that a cited page was retrieved, but not that the page supports the answer. Mistral once stated a vector size limit for Pinecone that the guide does not give, and its citation still passed this check. The run failed only because the task's expected outcome was known.

## Future Work

1. Add new tasks that were not used while writing the system prompt.
2. Repeat the deployed runs, so the two models can be compared there with more confidence.
3. Test more Bedrock models with the same suite.

## Getting Started

### Prerequisites

- Python 3.14
- An AWS account with Bedrock access in `us-east-1` to `global.amazon.ergo-1.0`, `mistral.mistral-large-3-675b-instruct`, and `global.moonshotai.kimi-k3.1`
- The [Datasheet RAG project](https://github.com/mibrahim20071030/RAG-MCP-on-AWS), with its database set up and the documents loaded

### Installation

The commands below are for Windows PowerShell and run from the repository folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest ruff
```

For local runs, install the requirements of the `datasheet-rag` folder as well, configure its database settings, and put the folder on the Python path:

```powershell
$env:PYTHONPATH = "<path to datasheet-rag>"
```

For runs against a deployed server, set these in `.env`:

| Setting | Value |
|---|---|
| `MCP_COGNITO_DOMAIN` | Address of the Cognito sign-in domain |
| `MCP_COGNITO_CLIENT_IDS` | ID of the Cognito app client |
| `MCP_SCOPE` | OAuth scope of the search tool |

Tracing is optional and needs `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL`. Without them, add `--no-trace` to the run commands.

### Usage

The runner prints the number of model calls and the cost, then asks for confirmation before any paid call.

- **One task:** `python -m evals.run --model ergo --only lookup-01 --no-trace`
- **Full local batch:** `python -m evals.run --model ergo --repeats 3 --parallel 3 --out runs/local.jsonl`
- **Deployed server:** `python -m evals.run --model ergo --mode http --url <server address> --out runs/http.jsonl`
- **Report:** `python -m evals.report runs/local.jsonl runs/http.jsonl --write RESULTS.md`
- **Tests:** `python -m pytest`, which makes no paid calls
