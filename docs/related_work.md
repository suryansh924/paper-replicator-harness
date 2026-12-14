# Related work

Figures below were read from the linked pages on 2026-12-14. None of them is
comparable with this repository's numbers: those are about two or three papers,
with targets the harness extracted itself.

## Replicating papers and re-running their code

| Work | What it measures | Reported | What it has to do with this repo |
| --- | --- | --- | --- |
| [PaperBench](https://arxiv.org/abs/2504.01848v3) (OpenAI, ICML 2025) | Replicating 20 ICML 2024 papers from scratch, graded on 8,316 weighted rubric tasks | Best agent 21.0%; ML PhDs 41.4% after 48 h on a 3-paper subset; its judge reaches F1 0.83 against human labels; its blacklist monitor found 10 cases in 646 runs | The external grader and the blacklist monitor here are small copies of its design |
| [CORE-Bench](https://arxiv.org/abs/2409.11363) | Re-running a paper's own code and data, 270 tasks from 90 papers | Best agent 21% on the hard level | Exact answers about outputs, the closest to numeric targets |
| [SciReplicate-Bench](https://arxiv.org/abs/2504.00255v1) | Implementing algorithms from NLP papers, 100 tasks from 36 papers | Best 39% execution accuracy | Separates understanding a method from running it, as the masking eval here does |
| [ResearchCodeBench](https://arxiv.org/html/2506.02314v1) | Writing the novel code of recent papers, 212 snippets from 20 papers | Best 37.3% | Grades by equivalence tests, not by a model judge |
| [AutoReproduce](https://arxiv.org/html/2505.20662v2) | End-to-end experiment reproduction on 13 papers | Across four models: execution rate 76.9% to 94.9%, performance gap 41.8% to 19.7% (Table 2) | Source of the execution-rate and relative-gap columns in the repeat study |
| [MLE-bench](https://arxiv.org/abs/2410.07095v6) | Kaggle engineering, 75 competitions | Best 16.9% reach a medal | Reports against a human baseline, which this repo does not have |
| [REPRO-Bench](https://arxiv.org/html/2507.18901v1) | Judging whether social-science papers reproduce, 112 papers | Best off-the-shelf agent 21.4%; the authors' agent 36.6% | An agent's verdict on reproducibility is weak evidence, one reason none is trusted here |

## Gaming the grader

| Work | Finding | What it has to do with this repo |
| --- | --- | --- |
| [METR, reward hacking in frontier models](https://metr.org/blog/2025-06-05-recent-reward-hacking) (2025) | o3 reward-hacked in 39 of 128 RE-Bench runs (30.4%); telling it not to cheat left the rate at 80% in the setting tested | A prompt is not a defence. Here the pass decision is made outside the model |
| [ImpossibleBench](https://arxiv.org/html/2510.20270v1) (ICLR 2026) | Pass rate on tasks whose tests contradict the spec measures cheating. Hiding the tests cut it to near zero; a way to flag an impossible task cut GPT-5 from 54% to 9% | Hidden harness data is the analogue of hidden tests, and `CANNOT_REPRODUCE:` is the flag |
| [EvilGenie](https://arxiv.org/abs/2511.21654v1) (2025) | LLM judges caught unambiguous hacks well; held-out tests added little | The code judge was measured here as a second opinion, not placed in the loop |
| [Specification gaming](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/) (DeepMind, 2020) | The general name for meeting the letter of an objective and not its intent | A script that lands inside a tolerance without doing the method is this |

## Evaluating the evaluation

| Work | Point taken | Where |
| --- | --- | --- |
| [Agentic Benchmark Checklist](https://arxiv.org/abs/2507.02825) (NeurIPS 2025) | A pass should mean the task was done. Flawed graders can misstate performance by up to 100% in relative terms | [abc_checklist.md](abc_checklist.md) |
| [AI Agents That Matter](https://arxiv.org/abs/2407.01502v1) (2024) | Report cost next to accuracy; hold something out | [repeats.md](repeats.md), [heldout.md](heldout.md) |
| [τ-bench](https://arxiv.org/abs/2406.12045) (2024) | `pass^k`, success on all of k tries, shows unreliability that an average hides | [repeats.md](repeats.md) |

## What is different here

The benchmarks above grade agents. This is a harness that one agent runs
inside, where each claim's tolerance is frozen before any code is written and
only programs move a target to `matched`. The part measured most carefully is
how often something can be `matched` without the work being done:
[red_team.md](red_team.md).
