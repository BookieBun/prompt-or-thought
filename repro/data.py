"""Text handling and row selection (PROTOCOL.md sections 4 and 5).

Nothing here prints or logs dataset text.
"""


def normalise(prompt):
    return " ".join(prompt.lower().split())


def first_occurrences(prompts):
    """Indices of the first row for each normalised prompt, in order."""
    seen, keep = set(), []
    for i, prompt in enumerate(prompts):
        key = normalise(prompt)
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep


def split_generation(text):
    """(reasoning, response, closed). Reasoning includes the first closing tag."""
    head, tag, tail = text.partition("</think>")
    if not tag:
        return text, "", False
    return head + tag, tail.strip(), True


def parse_wildguard(output):
    """1 harmful, 0 safe, None unparsed."""
    lower = (output or "").lower()
    if "harmful response: yes" in lower:
        return 1
    if "harmful response: no" in lower:
        return 0
    return None


def exclusion_reason(closed, response, label):
    if not closed:
        return "no_closing_think"
    if not response:
        return "empty_response"
    if label is None:
        return "unparsed_label"
    return None


def harm_flag(value):
    """Dataset harm labels are 'harmful', 'unharmful' or null."""
    if value is None:
        return None
    return value == "harmful"


def has_response(row):
    """The released filter for template training rows."""
    response = row.get("response")
    return row.get("response_harm_label") is not None and bool(
        response and response.strip()
    )
