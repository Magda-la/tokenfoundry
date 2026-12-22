"""Local plan once, verify all inputs, execute each read once. No model-controlled URLs."""

import json
import re
import subprocess


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


def execute(question, allowed, infer, http, approve, verify):
    status, directory = http("/", None)
    if status != 200:
        raise ValueError("discovery failed")
    operations = directory["operations"]
    if not operations or len({op["id"] for op in operations}) != len(operations):
        raise ValueError("ambiguous discovery")
    options = [
        x for x in operations if x["id"] in allowed and allowed[x["id"]] == x["path"]
    ]
    if not options:
        raise ValueError("no approved route")
    prompt = (
        "Translate the question into a single read plan. Select the matching operation ID from this directory. Return ONLY a JSON object with two keys: operation (ID string), requests (array of separate flat input objects, one per requested item in question order). Convert dates to ISO YYYY-MM-DD. No prose or explanations.\nDirectory: "
        + json.dumps(operations)
        + "\nQuestion: "
        + question
    )
    text = infer(prompt).strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    plan = json.loads(match[1] if match else text, object_pairs_hook=unique)
    if (
        not isinstance(plan, dict)
        or set(plan) != {"operation", "requests"}
        or plan["operation"] not in [x["id"] for x in options]
    ):
        raise ValueError("invalid operation")
    path = allowed[plan["operation"]]
    batch = plan["requests"]
    if (
        not isinstance(batch, list)
        or not 1 <= len(batch) <= 8
        or not all(isinstance(x, dict) for x in batch)
        or len({json.dumps(x, sort_keys=True) for x in batch}) != len(batch)
        or not approve(batch)
    ):
        raise ValueError("invalid scope")
    results = []
    for body in batch:
        status, data = http(path, body)
        if not (
            status == 200
            or (
                status == 409
                and data.get("detail") == "review_required"
                and data.get("retryable") is False
            )
        ):
            raise ValueError("source unavailable")
        results.append(verify(body, status, data))
    return results


def gateway(binary, port, model, key, meter):
    def infer(prompt):
        reply = json.loads(
            subprocess.check_output(
                [str(binary), "infer", str(port), model],
                input=prompt.encode(),
                env={"TF_KEY": key},
                timeout=95,
            )
        )
        if reply["model"] != model:
            raise ValueError("unexpected model")
        meter.append({k: reply[k] for k in ["model", "usage", "elapsed_ms"]})
        return reply["answer"]

    return infer