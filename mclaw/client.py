"""Minimal OpenAI-compatible chat client."""
import json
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
        try:
            with urlopen(request, timeout=self.timeout) as response:
                envelope = json.load(response)
        except HTTPError as exc:
            raise ValueError(f"{role}: model endpoint returned HTTP {exc.code}.") from None
        except (URLError, TimeoutError) as exc:
            raise ValueError(f"{role}: could not reach the model endpoint.") from exc
        try:
            choice = envelope["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError(f"{role}: model reached its output token limit.")
            content = choice["message"]["content"].strip()
            if content.startswith("```") and content.endswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(content)
        except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{role}: model did not return a JSON object.") from exc
        if not isinstance(result, dict):
            raise ValueError(f"{role}: model did not return a JSON object.")
        return result
