# Agent Harness and Evals: A Tool-Calling Agent Tested on 30 Tasks

A tool-calling agent on Amazon Bedrock that searches technical documents through a Model Context Protocol (MCP) server, with an automated evaluation suite that scores every run and records why each failure happened.

**Status:** Built and evaluated on two models, both locally and against the deployed server. Full results are in [RESULTS.md](RESULTS.md).

## Overview

Built a tool-calling agent that answers multi-step questions by searching technical documents, citing the PDF page behind each answer. Connected it to the remote MCP server from the [Datasheet RAG project](https://github.com/mibrahim20071030/RAG-MCP-on-AWS), with sign-in through Amazon Cognito. Wrote the agent loop from scratch on the Bedrock Converse API, without an agent framework, and set limits on steps, searches, and tokens. The agent returns a structured final answer, and its citations are checked against the retrieved pages. Designed a 30-task evaluation suite that combines checks done by code with a separate judge model, and includes tasks where the right move is not to search. Compared Amazon Ergo with Mistral Large 3 on the same tasks and sorted every failed run into a category.

**Documents covered:** 4 electronic component datasheets (STM32F205/207, ESP32, LM35, TCTH0xxxE) and 8 AWS guides on agentic AI, RAG, and vector databases.

## Results

Evaluated on 30 tasks. One run is one attempt at one task. Each model attempted every task 3 times locally and once on the deployed server, which gives 90 local runs and 30 deployed runs per model.

- Passed 90 of 90 local runs and 30 of 30 deployed runs with Amazon Ergo.
- Passed 84 of 90 local runs and 28 of 30 deployed runs with Mistral Large 3, at less than half of Ergo's model cost per run.
- Completed all 240 runs without an infrastructure failure.
- Finished a typical run in 2 model calls with either model.
- Completed a task on the deployed server in a median of 6.5 seconds with Ergo and 3.6 seconds with Mistral.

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

Ran both models on the same tasks with the same system prompt, tools, and limits, so the comparison measures the model.

- **Ergo was more reliable.** It passed every run. All of Mistral's failures were on multi-step questions and questions the documents cannot answer.
- **Mistral was cheaper.** It also passed every lookup, document selection, and no-search task.

## Agent Loop

![How one run works, from question to pass or fail](docs/agent-run.png)

The model must call a tool on every step: either `search_datasheets` or `submit_answer`. A submitted answer states whether it comes from the documents, from general knowledge, or cannot be found in the documents. An answer with missing or invalid fields is returned to the model, which can correct it. Code then checks every citation against the pages the agent retrieved, and a run that cites any other page fails. Each run is limited to 8 steps, 6 searches, and 150,000 tokens.

## Evaluation Suite

Each task lists the expected outcome, the pages that support it, and the facts the answer must contain. Code checks these first. The judge model then grades the tasks that have written criteria, but only when the code checks pass. Results are saved after every run, so an interrupted batch continues where it stopped. Infrastructure failures are counted separately from the agent's mistakes.

Every failed run was reviewed and given one category: the first thing that went wrong.

## Limitations

- **Not tested on new questions.** The same 30 tasks were used to improve the agent and to score it. After an early test run, the system prompt was changed to fix the failures it showed, and the final results come from those same tasks. Success rates on questions the agent was not tuned on could be lower.
- **Small deployed sample.** Each model ran each task once on the deployed server, so a difference of one or two runs there is not conclusive.
- **Missed values not searched for again.** In 4 of Mistral's 8 failed runs, the search results lacked a value the question needed, and Mistral did not search again for it. It gave a wrong answer in three of these runs, such as the LM35's minimum operating temperature as its minimum storage temperature. In the fourth, it reported two values as missing from the documents when they are there.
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
