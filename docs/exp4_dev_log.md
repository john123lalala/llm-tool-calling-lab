# Experiment 4 dev debugging log (at most 5 rounds; dev only, bugs only)

Dev = 30 tasks (single_hop 9, multi_hop 10, comparison 7, no_answer 4). Completion rate; "parse"
= model turns with at least one well-formed tool call / all model turns.

## Round 1 (initial code)
| system | condition | completion | single | multi | comparison | no_answer | parse | no answer call |
|---|---|---|---|---|---|---|---|---|
| closed book | normal | 0.067 | 0.00 | 0.00 | 0.00 | 0.50 | 0.70 | 9 |
| rule | normal | 0.433 | 0.78 | 0.10 | 0.43 | 0.50 | - | 0 |
| rule | faults | 0.400 | 0.78 | 0.10 | 0.29 | 0.50 | - | 0 |
| single call | normal | 0.567 | 0.78 | 0.20 | 0.71 | 0.75 | 1.00 | 0 |
| single call | faults | 0.567 | 0.78 | 0.20 | 0.71 | 0.75 | 1.00 | 0 |
| agent | normal | 0.400 | 0.67 | 0.20 | 0.29 | 0.50 | 0.92 | 6 |
| agent | faults | 0.467 | 0.78 | 0.30 | 0.29 | 0.50 | 0.92 | 7 |

Closed book: 0 of 26 answerable tasks correct (it guesses real-world names such as "Mountain
View" or refuses), as expected. Its 9 missing answer calls are plain-text `NOT FOUND {}` replies.

Bugs found:
- Plain-text endings instead of an `answer` call (agent 6, closed book 9).
- A loop: one agent run repeated the same search 7 times, then ended in plain text.
- Trajectories did not store tool results, so failures could not be analysed.

Not changed (model behaviour, not a bug): the agent usually answers after one search, from the
200-character snippets, without calling read (24 of 30 runs end after 2 steps).

## Round 2 changes
- All LLM prompts: "Always finish by calling the answer tool; never reply with plain text."
- Agent prompt: "Do not repeat a search you have already made; if the results do not help, read
  the most promising documents or search with different keywords."
- Trajectories now store every tool result.

## Round 2 results
| system | condition | completion | single | multi | comparison | no_answer | parse | no answer call |
|---|---|---|---|---|---|---|---|---|
| closed book | normal | 0.133 | 0.00 | 0.10 | 0.00 | 0.75 | 1.00 | 0 |
| single call | normal | 0.567 | 0.78 | 0.20 | 0.71 | 0.75 | 1.00 | 0 |
| agent | normal | 0.433 | 0.78 | 0.20 | 0.29 | 0.50 | 0.96 | 4 (3 plain text, 1 out of steps) |
| agent | faults | 0.367 | 0.67 | 0.10 | 0.29 | 0.50 | 0.95 | 4 |

Closed book now calls answer every time. Its one correct answerable task (dev-025, remote days)
is the answer "3" to a question whose answer can only be 1 to 4: a guess. Remaining agent
plain-text endings are mostly `NOT FOUND []` written as text; scored as failures, as the
protocol says. Remaining loop: dev-010 searched 10 times without reading.

Bug found: at the last step only `answer` is offered, but a `search` call the model still made
there was executed (and counted as a tool call).

## Round 3 changes
- At the last step, non-answer tool calls are not executed; the run ends as out_of_steps.

## Round 3 results (final dev state)
| system | condition | completion | single | multi | comparison | no_answer | parse | no answer call | mean steps | mean s/task |
|---|---|---|---|---|---|---|---|---|---|---|
| closed book | normal | 0.133 | 0.00 | 0.10 | 0.00 | 0.75 | 1.00 | 0 | 1 | 0.41 |
| rule | normal | 0.433 | 0.78 | 0.10 | 0.43 | 0.50 | - | 0 | 0 | 0.00 |
| rule | faults | 0.400 | 0.78 | 0.10 | 0.29 | 0.50 | - | 0 | 0 | 0.00 |
| single call | normal | 0.567 | 0.78 | 0.20 | 0.71 | 0.75 | 1.00 | 0 | 1 | 0.89 |
| single call | faults | 0.567 | 0.78 | 0.20 | 0.71 | 0.75 | 1.00 | 0 | 1 | - |
| agent | normal | 0.400 | 0.67 | 0.20 | 0.29 | 0.50 | 0.95 | 5 | 2.67 | 2.13 |
| agent | faults | 0.367 | 0.67 | 0.10 | 0.29 | 0.50 | 0.95 | 6 | 3.03 | 2.54 |

The agent's normal-run score moved from 0.433 (round 2) to 0.400 with no change that affects a
normal run that ends before step 10: one task flipped. vLLM batches concurrent requests, so
greedy outputs are not bit-reproducible run to run (seen in Experiment 3 too).

Under faults, the agent often gives up after a single failed search (4 of 9 tasks with an
injected failure answer `NOT FOUND` right away), although the prompt says it may try again; its
error recovery on dev is 0 of 9. The single-call system's retries hide almost every failure
(26 tasks had a failed call, the score is unchanged).

Debugging stopped after round 3: no remaining failure is a code bug. What is left is model
behaviour (answering from snippets, giving up after an error, plain-text `NOT FOUND`), which is
what Experiment 4 measures. Rounds used: 3 of 5.

## Agent-A frozen; Agent-B (rounds 4 and 5)
After round 3 Xin reviewed the trajectories: Agent-A rarely reads documents and gives up after
an error, while the non-agent systems retry in code. Agent-A (`agent`) is frozen as the naive
agent. Agent-B (`agent_b`) changes only the prompt and the loop, on principle, with no automatic
retry in code: snippets are truncated, read before answering; cite only documents read; on
ERROR retry or change keywords; NOT FOUND only after a successful search and a successful read
(enforced in the loop before the last step: an early NOT FOUND gets an error message as its tool
result).

## Round 4 (Agent-B, first version)
| system | condition | completion | single | multi | comparison | no_answer | parse | no answer call | steps (count) | reads/task | guard blocks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agent_b | normal | 0.233 | 0.56 | 0.10 | 0.14 | 0.00 | 0.93 | 8 | 2: 22, 10: 6 | 0.03 | 24 |
| agent_b | faults | 0.233 | 0.33 | 0.10 | 0.14 | 0.50 | 0.97 | 5 | 2: 16, 10: 12 | 0.03 | 50 |

Worse than Agent-A. Trajectories: the model still almost never calls read (1 read in 30 tasks).
When the guard rejects NOT FOUND, it searches again with similar keywords and answers NOT FOUND
again, until step 10. Plain-text endings remain (8).

Rerun of the round-4 code (logged by mistake under the tag r5 because the round-5 edit had
failed to apply; files renamed `*_r4rerun`): normal 0.233, faults 0.267, again 0.03 reads/task.
Kept only as a measure of run-to-run variation.

## Round 5 changes (last round)
- Agent-B prompt adds a typical sequence: search, read the one or two most relevant results,
  search for the next entity and read again if needed, then answer.
- The guard message names a document to read from the last successful search, e.g.
  `read("D061")`.

## Round 5 results (final; Agent-B frozen here, 5 of 5 rounds used)
| system | condition | completion | single | multi | comparison | no_answer | parse | no answer call | reads/task | guard blocks | mean s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agent_b | normal | 0.333 | 0.78 | 0.20 | 0.14 | 0.00 | 0.92 | 11 (9 plain text, 2 out of steps) | 0.97 | 1 | 3.78 |
| agent_b | faults | 0.500 | 0.89 | 0.20 | 0.29 | 0.75 | 0.93 | 9 (plain text) | 0.83 | 10 | 3.26 |

Step distribution, normal: 1: 1, 2: 7, 3: 8, 4: 6, 5: 4, 6: 1, 8: 1, 10: 2. The model now reads
(about one read per task, against 0.03 before). Plain-text endings rose to 9 per run. The faults
run scoring higher than the normal run shows how noisy n=30 is; dev numbers are not compared.
Error recovery on dev: 5 of 11.
