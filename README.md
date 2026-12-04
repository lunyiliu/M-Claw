<div align="center">

# M-Claw

### Synthesizing High-Quality Multilingual Instruction Data<br>through Expert-Guided Multi-Agent Collaboration

Python 3.8+ · 4 roles · 9 languages · 27,000 training examples

[Overview](#overview) · [Training data](#training-data) · [Quick start](#quick-start) · [Role prompts](#role-prompts)

</div>

---

## Overview

M-Claw creates multilingual instruction-tuning data from seed instructions. The
Planner uses domain counts and related examples to choose a learning objective.
The Generalizer drafts a complete example for that objective, the Optimizer
edits it for the intended reader, and the Quality Controller checks the
instruction, input, and answer together.

<div align="center">
  <img src="assets/workflow.png" alt="M-Claw's four synthesis roles and its sample repair and dataset planning loops." width="960">
</div>

Two feedback loops connect the roles. The Optimizer revises passages flagged by
the Quality Controller, which then inspects the revision. Accepted examples
update the dataset's domain counts and become available to the Planner when it
chooses the next objective.

## Training data

[Download the paper's 27,000-example training dataset](data/train.jsonl). It
contains 3,000 examples each in Arabic, Chinese, English, Indonesian, Malay,
Russian, Spanish, Tagalog, and Thai.

Each JSONL record contains `instruction`, `input`, and `response`. The input
is an empty string when the instruction needs no additional material.

## Quick start

Use Python 3.8 or later and an OpenAI-compatible chat completions endpoint.

```bash
git clone https://github.com/lunyiliu/M-Claw.git
cd M-Claw
export MCLAW_API_BASE=https://your-model-endpoint.example/v1
export MCLAW_API_KEY=your-model-api-key
export MCLAW_MODEL=your-model-id

python -m mclaw --seed "Explain why shadows change length during the day." --out output/train.jsonl
```

The command requests one accepted English example through all four roles. Set
`--language` and `--count` for a single language, or pass
`--targets '{"en":2,"es":2}'` for multiple languages. `--revisions` controls how
many times the Optimizer can revise each candidate after its first review.
`--max-decisions` bounds the number of Planner decisions. The command writes
the accepted examples and returns exit code 2 if it ends below the requested
targets. Each accepted example is saved as the run progresses. Choose a new
output path for each run. Transient model request failures are retried up to
three times, and any accepted examples remain available if the run stops.

To run with the included [example seed pool](examples/seeds.jsonl), use:

```bash
python -m mclaw --seeds examples/seeds.jsonl --out output/examples.jsonl
```

To supply your own seeds, pass a JSONL file with an `instruction` string on
each line. Seed records may also include `input` or `response`.
The Planner uses the included [domain hierarchy](mclaw/taxonomy.json) to track
coverage across 38 broad domains and 235 labels. The approach to multilingual
domain tagging is described in [*Beyond Scores and Rankings*](https://arxiv.org/abs/2611.40346v1).
Use `--taxonomy domains.json` to supply another hierarchy as a JSON object keyed
by domain label, with definitions, parent categories, or labeled examples as
values. Use
`--references references.jsonl` to supply verified material for cultural tasks.
Each reference requires a `text` field and can include a `title`,
`subject_culture`, and citation. The Planner can inspect and select relevant
references for the Generalizer.

Turn-by-turn settings default to the values in the paper. To change a role's
temperature or maximum output tokens, add repeatable `--temperature ROLE=VALUE`
or `--max-tokens ROLE=VALUE` options.

```bash
python -m mclaw --seed "Explain why shadows move." --out output/train.jsonl \
  --temperature generalizer=0.6 --max-tokens planner=4096
```

The role names are `planner`, `generalizer`, `optimizer` and `quality_controller`.

## Role prompts

| Role | What it reads and decides |
|---|---|
| [Planner](mclaw/prompts/planner.txt) | Reads domain counts, related examples, seeds, references, and the previous review. Chooses the target language, domain, and learning objective. |
| [Generalizer](mclaw/prompts/generalizer.txt) | Uses the selected seed, objective, and any references to draft an instruction, any supporting input, and a response. |
| [Optimizer](mclaw/prompts/optimizer.txt) | Edits for content, translation, and localization. Revises the affected passages when the Quality Controller reports a defect. |
| [Quality Controller](mclaw/prompts/quality_controller.txt) | Reviews the complete example and returns acceptance or the criteria and passages that require revision. |

## Third-party excerpts

- JSONL line 12,674 includes an excerpt from [Guanxi](https://en.wikipedia.org/wiki/Guanxi).
- JSONL line 16,695 includes excerpts from [Filial piety](https://en.wikipedia.org/wiki/Filial_piety)
  and [Chinese kinship](https://en.wikipedia.org/wiki/Chinese_kinship).

The excerpts are by the respective Wikipedia contributors and are used under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The excerpts
were selected and incorporated into training examples. The linked articles'
revision histories identify the contributors.
