"""Minimal OpenAI-compatible chat client."""
import json
import ssl
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ChatClient:
    def __init__(self, base_url, api_key, model, timeout):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def __call__(self, role, prompt, context, temperature, max_tokens):
        payload = {
            "model": self.model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        envelope = self.request_json(role, request)
        try:
            choice = envelope["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError(f"{role}: model reached its output token limit.")
            content = choice["message"]["content"].strip()
            if content.startswith("```") and content.endswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                if role != "planner" or choice.get("finish_reason") != "stop":
                    raise
                prefix, opening, payload = content.partition("{")
                explanation, newline, indentation = prefix.rpartition("\n")
                # The final object must start on its own line. Decode its entire suffix.
                if (not opening or not newline or indentation.strip()
                        or not any(char.isalpha() for char in explanation)
                        or any(char in explanation for char in "[]}`")):
                    raise
                result = json.loads(opening + payload)
        except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{role}: model did not return a JSON object.") from exc
        if not isinstance(result, dict):
            raise ValueError(f"{role}: model did not return a JSON object.")
        return result


    def request_json(self, role, request):
        attempts = 4
        for attempt in range(1, attempts + 1):
            delay = 2 ** attempt
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except HTTPError as exc:
                message = f"model endpoint returned HTTP {exc.code}"
                delay = max(delay, retry_after(exc.headers.get("Retry-After")))
                retryable = exc.code == 429 or (500 <= exc.code < 600 and exc.code not in (501, 505))
                exc.close()
            except (URLError, ConnectionError, TimeoutError, IncompleteRead) as exc:
                message = "could not reach or read from the model endpoint"
                retryable = not isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError)
            if not retryable:
                raise ValueError(f"{role}: {message}.") from None
            if attempt == attempts or delay > 60:
                raise ValueError(f"{role}: {message} after {attempt} attempt(s).") from None
            sleep(delay)


def retry_after(value):
    """Interpret the standard Retry-After header in seconds."""
    if not value:
        return 0
    if value.isdecimal():
        return int(value)
    try:
        at = parsedate_to_datetime(value)
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        return (at - datetime.now(timezone.utc)).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return 0
