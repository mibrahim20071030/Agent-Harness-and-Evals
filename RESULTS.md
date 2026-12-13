# Results: tool-calling agent

An agent (a language model that can call tools) answered questions with one search tool over 12 documents: 4 electronic datasheets and 8 AWS guides. There are 30 tasks, and each model was given every task 1 or 3 times. In some tasks the right move is not to search.

## Results

|  | ergo, local | mistral, local | ergo, http | mistral, http |
| --- | --- | --- | --- | --- |
| Model ID | global.amazon.ergo-1.0 | mistral.mistral-large-3-675b-instruct | global.amazon.ergo-1.0 | mistral.mistral-large-3-675b-instruct |
| Finished runs | 90 of 90 | 90 of 90 | 30 of 30 | 30 of 30 |
| **Success rate** (runs that passed) | 90 of 90 (100%) | 84 of 90 (93%) | 30 of 30 (100%) | 28 of 30 (93%) |
| Tasks passed every time | 30 of 30 | 26 of 30 | 30 of 30 | 28 of 30 |
| Median steps per run (a step is one model call) | 2 | 2 | 2 | 2 |
| Median tokens per run (a token is a piece of a word) | 7,479 | 6,175.5 | 7,366 | 5,860.5 |
| Agent model cost per run | $0.0118 | $0.0044 | $0.0113 | $0.0050 |
| Agent model cost in total | $1.06 | $0.40 | $0.34 | $0.15 |
| Judge cost in total (the model that grades answers) | $0.41 | $0.42 | $0.14 | $0.13 |
| Infrastructure failures (not the agent's doing) | 0 | 0 | 0 | 0 |

## Success per kind of task

Runs that passed, of the finished runs.

| Kind of task | ergo, local | mistral, local | ergo, http | mistral, http |
| --- | --- | --- | --- | --- |
| lookup | 24 of 24 | 24 of 24 | 8 of 8 | 8 of 8 |
| multi_step | 24 of 24 | 19 of 24 | 8 of 8 | 7 of 8 |
| selection | 12 of 12 | 12 of 12 | 4 of 4 | 4 of 4 |
| not_in_documents | 15 of 15 | 14 of 15 | 5 of 5 | 4 of 5 |
| no_search | 15 of 15 | 15 of 15 | 5 of 5 | 5 of 5 |

## Failures

Each failed run has one category: the first thing that went wrong.

### Agent failures

| Category | ergo, local | mistral, local | ergo, http | mistral, http | Meaning |
| --- | --- | --- | --- | --- | --- |
| under_search | 0 | 2 | 0 | 0 | Stopped searching too early |
| wrong_citation | 0 | 2 | 0 | 0 | Cited a wrong page, a page it never retrieved, or no page |
| wrong_answer | 0 | 2 | 0 | 1 | The answer is wrong or leaves something out |
| wrong_status | 0 | 0 | 0 | 1 | Wrong about whether the documents hold the answer |

### Not the agent's doing, reported separately

| Category | ergo, local | mistral, local | ergo, http | mistral, http | Meaning |
| --- | --- | --- | --- | --- | --- |
| infrastructure | 0 | 0 | 0 | 0 | The run broke outside the agent, such as a network fault. Not in the success rate; every attempt is counted |
| retrieval_or_data | 0 | 0 | 0 | 0 | The search or the stored documents did not supply what was needed. Counts as not passed |
| eval_error | 0 | 0 | 0 | 0 | The task or its check was wrong. It must be fixed and scored again |

## Failed runs

A run with a note was reviewed. Without a note, the category is the one suggested by code.

| Run | Category | Note |
| --- | --- | --- |
| mistral-local-multi-01-2 | wrong_answer | Gave both frequencies correctly but never said which chip has the higher one. |
| mistral-local-multi-05-1 | under_search | Asked for only 5 results, missed the page that names the company, did not search again and named the wrong one. |
| mistral-local-multi-05-2 | wrong_citation | Right answer, but it also cited a page its searches never returned. |
| mistral-local-multi-08-2 | under_search | Asked for only 3 results per part, then said two of the four values are not in the documents without searching for them again. |
| mistral-local-multi-08-3 | wrong_answer | Gave the LM35's operating minimum as its storage minimum. No passage it had held the storage value. |
| mistral-local-absent-03-3 | wrong_citation | Rightly said the documents lack the answer, but added citations, which the instructions forbid for that status. |
| mistral-http-multi-08-1 | wrong_answer | Gave the LM35's operating minimum as its storage minimum. No passage it had held the storage value. |
| mistral-http-absent-05-1 | wrong_status | Stated a limit of 10,000 dimensions for Pinecone. The guide gives none; the 10,000 in its passages is a limit on indexes in Amazon S3 Vectors. |

## Search times

|  | ergo, http | mistral, http |
| --- | --- | --- |
| Searches | 47 | 39 |
| Median time | 0.84 s | 0.70 s |
| Longest time | 3.96 s | 2.02 s |

## How to read these numbers

- **local**: the search server (Project 3) ran inside the test runner, on the Aurora database. Its per-user and daily limits were off, and tool results were cached (saved and used again for the same search).
- **http**: the agent used the deployed server over the internet, with no tool cache.
- Search times come only from uncached searches on the deployed server. Waiting for rate limits is not included. The server keeps the vector of every question (an embedding, a list of numbers that stands for its meaning) and the reranker's scores (a second model that orders the passages). A question sent before can skip one or both paid calls, and is then faster. The saved scores of our earlier test questions are deleted before each deployed pass (scripts/clear_test_reranks.py); the vectors are kept.
- The system prompt (the agent's fixed instructions) was changed after seeing failures on these same tasks. The success rate is therefore not a measure on unseen tasks.
- One expected outcome was corrected after the final runs. A right answer to `multi-05` had failed because it cited page 11 of the agentic AI foundations guide, which also supports the answer but was not on the list of accepted pages. The page was added and every saved run was scored again. This moved ergo, local from 89 to 90 of 90; no other run changed between pass and fail.
- A run passes if every check done by code passes and, for tasks with yes or no criteria, a separate model (the judge) finds that all of them are met.
- Steps, tokens and costs cover finished runs only. Tokens include cached ones, and so do the costs.
- Temperature (how randomly a model picks the next word): ergo, local: model default; mistral, local: 0.05; ergo, http: model default; mistral, http: 0.05.
