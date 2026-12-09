<div align="center">

# M-Claw

### Synthesizing High-Quality Multilingual Instruction Data<br>through Expert-Guided Multi-Agent Collaboration

**Turn seed tasks into multilingual instruction data for model training.**

![Python 3.8 or later](https://img.shields.io/badge/Python-3.8%2B-3776AB)
![Four agents](https://img.shields.io/badge/Agents-4-7B61A8)
![Nine languages](https://img.shields.io/badge/Languages-9-198F78)
![27,000 training examples](https://img.shields.io/badge/Training_examples-27%2C000-E38A27)

[Overview](#overview) · [Dataset](#dataset) · [Quick start](#quick-start) · [Role prompts](#role-prompts) · [Citation](#citation)

</div>

---

## Overview

A multilingual training example needs an answer that is accurate, complete and
appropriate for its audience. The dataset also needs a range of examples across
domains and languages. M-Claw assigns these tasks to four roles. The Planner
chooses a domain, seed and learning objective, the Generalizer writes an example,
the Optimizer edits it, and the Quality Controller reviews it.

<div align="center">
  <img src="assets/workflow.png" alt="M-Claw's four synthesis roles and its sample repair and dataset planning loops." width="960">
</div>

- **Sample repair loop.** The Quality Controller flags specific issues, the
  Optimizer revises the example, and the Quality Controller checks it again.
- **Dataset planning loop.** Accepted examples update coverage counts. The
  Planner uses those counts, related examples and the latest review when
  choosing the next task.

---

## Dataset

The training set contains 3,000 examples in each language.

| Language | Code | Examples |
| --- | --- | ---: |
| Arabic | `ar` | 3,000 |
| Chinese | `zh` | 3,000 |
| English | `en` | 3,000 |
| Indonesian | `id` | 3,000 |
| Malay | `ms` | 3,000 |
| Russian | `ru` | 3,000 |
| Spanish | `es` | 3,000 |
| Tagalog | `tl` | 3,000 |
| Thai | `th` | 3,000 |
| **Total** | | **27,000** |

[Download the training dataset](https://raw.githubusercontent.com/lunyiliu/M-Claw/main/data/train.jsonl)

Each JSONL row has three string fields, `instruction`, `input` and `response`.
Read it with Python’s standard library.

```python
import json

with open("data/train.jsonl", encoding="utf-8") as stream:
    row = json.loads(next(stream))

for field in ("instruction", "input", "response"):
    print(row[field])
```

---

## Quick start

### 1. Clone the repository

Use Python 3.8 or later.

```bash
git clone https://github.com/lunyiliu/M-Claw.git
cd M-Claw
```

### 2. Configure your model endpoint

Set the base URL and model name for an OpenAI-compatible chat completions
endpoint. Set the API key if your endpoint requires one.

```bash
export MCLAW_API_BASE=https://your-model-endpoint.example/v1
export MCLAW_API_KEY=your-model-api-key
export MCLAW_MODEL=your-model-id
```

### 3. Generate instruction data

Generate one English example from a single seed, or use the supplied 36 seeds
to request two English and two Spanish examples.

```bash
python3 -m mclaw --seed "Explain why shadows change length during the day." --out output/train.jsonl

python3 -m mclaw --seeds examples/seeds.jsonl \
  --targets '{"en":2,"es":2}' --out output/examples.jsonl
```

A seed file contains one JSON object per line with an `instruction` string.
A seed may also supply `input`, `response` or worked `instances`. Use
`--seeds seed_tasks.jsonl` with the 175 original
[Self-Instruct seeds](https://github.com/yizhongw/self-instruct/blob/0b26ccaa415992100fa32df62d41b994cf928e23/data/seed_tasks.jsonl).

```json
{"instruction":"Explain why shadows change length during the day."}
```

Use `--taxonomy domains.json` to supply a JSON object keyed by domain label.
Use `--references references.jsonl` to supply cultural reference text. Each
reference row needs a `text` string. Fields such as `title`, `subject_culture`
and `citation` can identify the source and community.

```json
{"title":"Source title","subject_culture":"Community name","text":"Relevant passage from your source.","citation":"Source citation"}
```

Choose a fresh `--out` path for each run. The CLI writes accepted examples to
that JSONL file using the same three fields as the training dataset. Accepted
rows are saved as the run progresses. A partial result is available at the
same path if the run stops early. Run `python3 -m mclaw --help` for generation
options.

---

## Role prompts

The CLI loads [`mclaw/role_criteria.json`](mclaw/role_criteria.json) for each run.
Every request pairs a role's system prompt with a user JSON object whose
top-level `criteria` contains only that role's entry. Edit the corresponding
entry to change its standards, or edit the linked prompt to change how the role
applies them.

| Role | System prompt | Static criteria and sources | Dynamic fields in the user message |
| --- | --- | --- | --- |
| Planner | [`planner.txt`](mclaw/prompts/planner.txt) | Coverage, domain boundaries, audience and review decisions. Domain hierarchy from [DiagAnchor](https://arxiv.org/abs/2611.40346v1). | `targets`, `counts`, `domain_counts`, `taxonomy`, `seed_count`, `seed_catalog`, `references` (catalog), `retained_ids`, `previous_review` and `query_history` |
| Generalizer | [`generalizer.txt`](mclaw/prompts/generalizer.txt) | Task design from [Self-Instruct](https://aclanthology.org/2023.acl-long.754/), register and usage guidance from [MIDB](https://arxiv.org/abs/2505.17671), and cultural grounding from [C-Mining](https://arxiv.org/abs/2604.15675) and [M-SQE](https://arxiv.org/abs/2609.18445). | `task` with language, domain, objective, subject culture, selected seed and references. `existing_example` is supplied when revising. |
| Optimizer | [`optimizer.txt`](mclaw/prompts/optimizer.txt) | 10 content, 6 translation and 4 localization criteria. Sources are [MIDB](https://arxiv.org/abs/2505.17671) and [M-DaQ](https://arxiv.org/abs/2509.15549). | `task` (including `task.seed` and `task.references`), `draft` and `qc_feedback` |
| Quality Controller | [`quality_controller.txt`](mclaw/prompts/quality_controller.txt) | Four general checks from [CoachLM](https://arxiv.org/abs/2311.13246) and three multilingual checks from [MIDB](https://arxiv.org/abs/2505.17671). | `task` (including `task.seed` and `task.references`) and `example` (the instruction, input and response) |

The [CLI](mclaw/__main__.py) loads the whole domain hierarchy from
[`mclaw/taxonomy.json`](mclaw/taxonomy.json) by default. Use `--taxonomy` to
supply another file. The [pipeline](mclaw/pipeline.py) sends the Planner each
language's target, accepted count and counts by domain. The Planner can retrieve
accepted instructions, inputs and responses, and it receives the last review
before choosing the next task.

For each task, the Planner chooses a language and a `seed_id` from the pool
provided via `--seed` or `--seeds`, and may choose `reference_ids` from the
reference catalog. The pipeline resolves those IDs to the seed and reference
objects and passes them to the Generalizer, Optimizer and Quality Controller
as `task.seed` and `task.references`. The same task materials are used when the
Quality Controller sends a draft back to the Optimizer. Without
`--references`, the reference catalog and `task.references` are empty.

The [example reference file](examples/cultural_references.jsonl) contains two
short summaries for trying the public CLI. Each item includes its source URL,
title, subject community and reference text. Supply your own JSONL file with
`--references` to use other materials.

```bash
python3 -m mclaw --seeds examples/seeds.jsonl \
  --references examples/cultural_references.jsonl \
  --targets '{"id":1,"th":1}' --out output/cultural-demo.jsonl
```

<details>
<summary>Quality Controller criteria and return fields</summary>

The [Quality Controller entries](mclaw/role_criteria.json) define the exact
four general and three multilingual check keys. Keep the seven keys when
editing their descriptions. The Quality Controller returns a `checks` object
with a Boolean for each key and an `issues` list. Each issue gives a
`criterion`, `field`, `passage` and `reason`. An accepted example has all
seven checks set to `true` and an empty `issues` list.

</details>

---

## Repository layout

```text
M-Claw/
├── README.md
├── assets/
│   └── workflow.png
├── data/
│   └── train.jsonl
├── examples/
│   ├── cultural_references.jsonl
│   └── seeds.jsonl
└── mclaw/
    ├── __init__.py
    ├── __main__.py
    ├── client.py
    ├── pipeline.py
    ├── role_criteria.json
    ├── taxonomy.json
    └── prompts/
        ├── planner.txt
        ├── generalizer.txt
        ├── optimizer.txt
        └── quality_controller.txt
```

## Tests

Check the CLI and the bundled JSONL files offline from the repository root.

```bash
python3 -m mclaw --help
python3 - <<'PY'
import json

with open("data/train.jsonl", encoding="utf-8") as stream:
    count = 0
    for line in stream:
        row = json.loads(line)
        assert set(row) == {"instruction", "input", "response"}
        assert all(isinstance(value, str) for value in row.values())
        count += 1
    assert count == 27_000

with open("examples/seeds.jsonl", encoding="utf-8") as stream:
    seeds = [json.loads(line) for line in stream]
    assert len(seeds) == 36
    assert all(isinstance(seed["instruction"], str) and seed["instruction"].strip()
               for seed in seeds)

print("Dataset and seed checks passed.")
PY
```

## Citation

```bibtex
@misc{liu2026mclaw,
  title = {{M-Claw: Synthesizing High-Quality Multilingual Instruction Data through Expert-Guided Multi-Agent Collaboration}},
  author = {Liu, Yilun and Miao, Lingqi and Tao, Shimin and Zhang, Li and Liu, Chenxin and Li, Haofeng and Gong, Yuanze and Zhang, Miao and Liu, Chen and Meng, Xiaojun and Deng, Liqun and Wei, Daimeng},
  year = {2026},
  url = {https://github.com/lunyiliu/M-Claw}
}
```
