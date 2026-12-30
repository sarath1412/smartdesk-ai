import json
import logging
import os
import time

from answer import CHAT_MODEL

log = logging.getLogger("smartdesk")

MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "3"))
RETRY_DELAY = float(os.environ.get("RETRY_DELAY", "1"))


def with_retries(action, attempts=None):
    attempts = attempts or MAX_ATTEMPTS
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as error:
            log.warning("Attempt %d of %d failed: %s", attempt, attempts, error)
            if attempt == attempts:
                raise
            time.sleep(RETRY_DELAY * attempt)


def parse_json(raw):
    text = (raw or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("The AI reply did not contain JSON.")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("The AI reply was not a JSON object.")
    return data


def ask_json(client, system_prompt, user_text):
    def call():
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
        )
        return response.choices[0].message.content

    return parse_json(with_retries(call))
