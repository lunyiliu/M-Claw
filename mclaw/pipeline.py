"""Run the four roles and update the dataset with their review outcomes."""
import json
from collections import Counter
from pathlib import Path

FIELDS = ("instruction", "input", "response")
ROLE_SETTINGS = {
    "planner": (0.7, 8192),
    "generalizer": (0.8, 4096),
    "optimizer": (0.3, 4096),
    "quality_controller": (0.0, 2048),
}


def training_fields(value):
    """Return the fields consumed by an instruction-tuning trainer."""
    if not isinstance(value, dict) or any(not isinstance(value.get(field), str) for field in FIELDS):
        raise ValueError("Expected string instruction, input and response fields.")
    return {field: value[field] for field in FIELDS}


def review(value, required_checks):
    """Read the QC verdict and preserve its feedback for the Optimizer."""
    checks = value.get("checks")
    issues = value.get("issues")
    if not isinstance(checks, dict) or set(checks) != required_checks:
        raise ValueError("QC must return all seven checklist criteria.")
    if any(type(result) is not bool for result in checks.values()) or not isinstance(issues, list):
        raise ValueError("QC must return Boolean checks and a list of issues.")
    failed = {criterion for criterion, ok in checks.items() if not ok}
    reported = set()
    for issue in issues:
        if not isinstance(issue, dict) or issue.get("criterion") not in failed:
            raise ValueError("Each QC issue must identify a failed criterion.")
        if issue.get("field") not in (*FIELDS, "example"):
            raise ValueError("Each QC issue must identify the affected field or example.")
        reason = issue.get("reason")
        if not isinstance(issue.get("passage"), str) or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Each QC issue requires a passage and a reason.")
        reported.add(issue["criterion"])
    if reported != failed:
        raise ValueError("QC must provide feedback for every failed criterion.")
    return {"accepted": not failed, "checks": checks, "issues": issues}


class Synthesis:
    def __init__(self, client, seeds, targets, domains, references, revisions, planner_queries, role_settings):
        self.client = client
        self.targets = targets
        self.domains = domains
        self.revisions = revisions
        self.planner_queries = planner_queries
        self.role_settings = role_settings
        criteria_path = Path(__file__).with_name("role_criteria.json")
        self.role_criteria = json.loads(criteria_path.read_text(encoding="utf-8"))
        self.qc_checks = {
            key for group in self.role_criteria["quality_controller"].values() for key in group
        }
        if len(self.qc_checks) != 7:
            raise ValueError("Role criteria must define seven distinct QC checks.")
        self.seeds = {f"seed-{i}": item for i, item in enumerate(seeds, 1)}
        self.seed_catalog = {}
        if len(self.seeds) <= 64:
            for identifier, seed in self.seeds.items():
                task = " ".join(seed["instruction"].split())
                self.seed_catalog[identifier] = task if len(task) <= 160 else task[:159] + "…"
        self.references = {f"ref-{i}": item for i, item in enumerate(references, 1)}
        self.examples = {}
        self.retained = set()
        self.latest = None
        self.next_example = 1

    def call(self, role, packet):
        prompt = Path(__file__).with_name("prompts") / f"{role}.txt"
        temperature, max_tokens = self.role_settings[role]
        context = {**packet, "criteria": self.role_criteria[role]}
        return self.client(role, prompt.read_text(encoding="utf-8"), context, temperature, max_tokens)

    def query(self, request):
        name = request.get("collection")
        collections = {"seeds": self.seeds, "references": self.references, "examples": self.examples}
        if name not in collections:
            return {"error": "Unknown collection."}
        rows = collections[name]
        offset = max(0, int(request.get("offset", 0)))
        limit = max(1, min(12, int(request.get("limit", 5))))
        keywords = str(request.get("query", "")).casefold().split()
        ids = request.get("ids") or list(rows)
        matches = []
        for identifier in ids:
            row = rows.get(identifier)
            if row is None:
                continue
            if any(request.get(key) and row.get(key) != request[key] for key in ("language", "domain")):
                continue
            body = " ".join(str(value) for value in row.values()).casefold()
            if keywords and not any(term in body for term in keywords):
                continue
            matches.append({**row, "id": identifier})
        return {"collection": name, "total": len(matches), "items": matches[offset:offset + limit]}

    def counts(self):
        counts = Counter(row["language"] for row in self.examples.values())
        return {language: counts[language] for language in self.targets}

    def plan(self):
        coverage = {language: Counter() for language in self.targets}
        for row in self.examples.values():
            coverage[row["language"]][row["domain"]] += 1
        evidence = []
        for _ in range(self.planner_queries + 1):
            proposed = self.call("planner", {
                "targets": self.targets, "counts": self.counts(), "domain_counts": coverage,
                "taxonomy": self.domains, "seed_count": len(self.seeds),
                "seed_catalog": self.seed_catalog,
                "references": [
                    {"id": key, "title": row.get("title"), "subject_culture": row.get("subject_culture")}
                    for key, row in self.references.items()
                ],
                "retained_ids": sorted(self.retained), "previous_review": self.latest,
                "query_history": evidence,
            })
            queries = proposed.get("queries")
            if not queries:
                return proposed
            if not isinstance(queries, list) or any(not isinstance(query, dict) for query in queries):
                raise ValueError("Planner queries must be a list of objects.")
            evidence.extend(self.query(query) for query in queries)
        raise ValueError("Planner passed the material-query limit without choosing an action.")

    def task(self, plan):
        language = plan.get("language")
        domain = plan.get("domain")
        objective = plan.get("objective")
        if language not in self.targets or any(not isinstance(v, str) or not v.strip() for v in (domain, objective)):
            raise ValueError("Planner must choose a configured language, a domain and a learning objective.")
        if domain not in self.domains:
            raise ValueError("Planner must choose a domain from the supplied taxonomy.")
        seed_id = plan.get("seed_id")
        reference_ids = plan.get("reference_ids", [])
        if seed_id not in self.seeds or not isinstance(reference_ids, list) or any(
            ref not in self.references for ref in reference_ids
        ):
            raise ValueError("Planner chose an unknown seed or reference.")
        existing_id = plan.get("example_id") if plan["action"] == "revise" else None
        if plan["action"] == "revise":
            previous = self.examples.get(existing_id)
            if previous is None or previous["language"] != language or existing_id in self.retained:
                raise ValueError("Planner must revise an eligible accepted record in the same language.")
        elif self.counts()[language] >= self.targets[language]:
            raise ValueError("Planner must generate for a language with remaining capacity.")
        return existing_id, {
            "language": language, "domain": domain, "objective": objective,
            "subject_culture": plan.get("subject_culture", ""),
            "seed": self.seeds[seed_id],
            "references": [self.references[ref] for ref in reference_ids],
        }

    def synthesize(self, plan, on_accept=None):
        existing_id, task = self.task(plan)
        material = {"task": task}
        if existing_id is not None:
            material["existing_example"] = self.examples[existing_id]["example"]
        draft = training_fields(self.call("generalizer", material))
        feedback = None
        for _ in range(self.revisions + 1):
            draft = training_fields(self.call("optimizer", {
                "task": task, "draft": draft, "qc_feedback": feedback,
            }))
            verdict = self.call("quality_controller", {"task": task, "example": draft})
            feedback = review(verdict, self.qc_checks)
            if feedback["accepted"]:
                identifier = existing_id or f"example-{self.next_example}"
                if on_accept is not None:
                    replacement = None
                    if existing_id is not None:
                        replacement = (draft if key == identifier else row["example"]
                                       for key, row in self.examples.items())
                    on_accept(draft, replacement)
                self.examples[identifier] = {
                    "language": task["language"], "domain": task["domain"],
                    "objective": task["objective"], "example": draft,
                }
                if existing_id is None:
                    self.next_example += 1
                break
        else:
            identifier = existing_id
        self.latest = {
            "action": plan["action"], "example_id": identifier, "draft": draft,
            "language": task["language"], "domain": task["domain"],
            "objective": task["objective"], "verdict": feedback,
        }

    def run(self, max_decisions, on_accept=None):
        for _ in range(max_decisions):
            if self.counts() == self.targets:
                break
            plan = self.plan()
            action = plan.get("action")
            if action == "finish":
                break
            if action == "retain":
                identifier = plan.get("example_id")
                if identifier not in self.examples:
                    raise ValueError("Planner can only retain an accepted example.")
                self.retained.add(identifier)
                self.latest = {"action": action, "example_id": identifier}
            elif action in ("generate", "revise"):
                self.synthesize(plan, on_accept)
            else:
                raise ValueError("Planner returned an unknown action.")
        return [row["example"] for row in self.examples.values()]
