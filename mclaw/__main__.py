"""Command-line entry point for M-Claw synthesis."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .client import ChatClient
from .pipeline import ROLE_SETTINGS, Synthesis


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class Output:
    """Store accepted rows in an output file owned by this run."""

    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("xb"):
            pass

    def save(self, example, replacement=None):
        if replacement is not None:
            self.replace(replacement)
            return
        row = (json.dumps(example, ensure_ascii=False) + "\n").encode("utf-8")
        with self.path.open("r+b", buffering=0) as stream:
            end = stream.seek(0, os.SEEK_END)
            try:
                if stream.write(row) != len(row):
                    raise OSError("Unable to write a complete output row.")
                os.fsync(stream.fileno())
            except (OSError, KeyboardInterrupt):
                stream.truncate(end)
                os.fsync(stream.fileno())
                raise

    def replace(self, examples):
        # An accepted revision updates a row in place. Publish the new file all at once.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            try:
                for example in examples:
                    stream.write(json.dumps(example, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                temp_path.replace(self.path)
            finally:
                temp_path.unlink(missing_ok=True)


def role_settings(temperatures, token_limits):
    settings = dict(ROLE_SETTINGS)
    for options, setting, convert in (
        (temperatures, "temperature", float), (token_limits, "max-tokens", int)
    ):
        for option in options:
            role, separator, raw = option.partition("=")
            if not separator or role not in settings:
                raise ValueError(f"--{setting} expects ROLE=VALUE for: {', '.join(settings)}.")
            value = convert(raw)
            temperature, max_tokens = settings[role]
            if setting == "temperature":
                if not 0 <= value <= 2:
                    raise ValueError("Temperature must be between 0 and 2.")
                temperature = value
            else:
                if value < 1:
                    raise ValueError("Max tokens must be positive.")
                max_tokens = value
            settings[role] = (temperature, max_tokens)
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    seed = parser.add_mutually_exclusive_group(required=True)
    seed.add_argument("--seed", help="A single seed instruction.")
    seed.add_argument("--seeds", type=Path, help="JSONL seed objects with an instruction field.")
    parser.add_argument("--out", type=Path, required=True, help="New JSONL path for accepted examples.")
    parser.add_argument("--language", default="en", help="Target language code for a single-language run.")
    parser.add_argument("--count", type=int, default=1, help="Accepted record target for --language.")
    parser.add_argument("--targets", help='JSON language targets, for example {"es":2,"en":3}.')
    parser.add_argument("--taxonomy", type=Path, default=Path(__file__).with_name("taxonomy.json"),
                        help="JSON object of domain labels. Defaults to the included domain hierarchy.")
    parser.add_argument("--temperature", action="append", default=[], metavar="ROLE=VALUE",
                        help="Override a role's temperature. Repeat for multiple roles.")
    parser.add_argument("--max-tokens", action="append", default=[], metavar="ROLE=VALUE",
                        help="Override a role's output token limit. Repeat for multiple roles.")
    parser.add_argument("--references", type=Path, help="Optional JSONL cultural reference objects.")
    parser.add_argument("--revisions", type=int, default=2, help="Local repair limit per candidate.")
    parser.add_argument("--planner-queries", type=int, default=4, help="Material-query rounds per planning decision.")
    parser.add_argument("--max-decisions", type=int, help="Total planning decision limit. Defaults to three times the target.")
    parser.add_argument("--timeout", type=float, default=180, help="Model request timeout in seconds.")
    parser.add_argument("--model", default=os.environ.get("MCLAW_MODEL"), help="Model identifier.")
    parser.add_argument("--api-base", default=os.environ.get("MCLAW_API_BASE"), help="OpenAI-compatible API base URL.")
    args = parser.parse_args()
    if not args.api_base or not args.model:
        parser.error("Set MCLAW_API_BASE and MCLAW_MODEL or provide --api-base and --model.")
    output = None
    try:
        seeds = [{"instruction": args.seed}] if args.seed is not None else jsonl(args.seeds)
        if not seeds or any(not isinstance(item, dict) or not isinstance(item.get("instruction"), str)
                            or not item["instruction"].strip() for item in seeds):
            raise ValueError("Provide at least one seed with a non-empty instruction.")
        targets = json.loads(args.targets) if args.targets else {args.language: args.count}
        if not isinstance(targets, dict) or not targets or any(
            not language.strip() or type(count) is not int or count < 1 for language, count in targets.items()
        ):
            raise ValueError("Provide positive integer targets keyed by language code.")
        domains = json.loads(args.taxonomy.read_text(encoding="utf-8"))
        if not isinstance(domains, dict) or not domains or any(not label.strip() for label in domains):
            raise ValueError("Taxonomy must be a non-empty JSON object keyed by domain label.")
        settings = role_settings(args.temperature, args.max_tokens)
        references = jsonl(args.references) if args.references else []
        if any(not isinstance(item, dict) or not isinstance(item.get("text"), str)
               or not item["text"].strip() for item in references):
            raise ValueError("Each cultural reference needs non-empty text.")
        max_decisions = args.max_decisions if args.max_decisions is not None else 3 * sum(targets.values())
        if min(args.revisions, args.planner_queries) < 0 or max_decisions < 1 or args.timeout <= 0:
            raise ValueError("Limits and timeout must permit at least one planning decision.")
        client = ChatClient(args.api_base, os.environ.get("MCLAW_API_KEY"), args.model, args.timeout)
        synthesis = Synthesis(
            client, seeds, targets, domains, references, args.revisions, args.planner_queries, settings,
        )
        output = Output(args.out)
        examples = synthesis.run(max_decisions, on_accept=output.save)
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        message = "Interrupted." if isinstance(exc, KeyboardInterrupt) else str(exc)
        if output is not None:
            message += (f" Preserved {len(synthesis.examples)} of {sum(targets.values())}"
                        f" requested examples in {args.out}.")
        parser.exit(130 if isinstance(exc, KeyboardInterrupt) else 1, f"mclaw: {message}\n")
    print(f"Wrote {len(examples)} of {sum(targets.values())} requested examples to {args.out}")
    return 0 if synthesis.counts() == targets else 2


if __name__ == "__main__":
    raise SystemExit(main())
