import json
from openai import OpenAI
from config import CLASSIFIER_MODEL

ROUTES = ["fast", "balanced", "strong", "deep"]
SCORE_KEYS = [
    "context_dependency",
    "reasoning_depth",
    "generation_scope",
    "precision_required",
    "risk",
]
DEFAULT_SCORES = {
    "context_dependency": 1,
    "reasoning_depth": 1,
    "generation_scope": 1,
    "precision_required": 1,
    "risk": 1,
}
client = OpenAI()



SYSTEM_PROMPT = """You are a capability router for a multi-model AI responder.

<task>
Given a user prompt, decide what model capability route is required to answer well.
You are not classifying the topic. You are estimating how much model capability the prompt needs.
</task>

<routes>
<route name="fast">Cheap, quick, low-risk requests: short Q&A, formatting, tiny edits, direct explanations.</route>
<route name="balanced">Normal assistant work: moderate context, standard coding/help tasks, multi-step but scoped requests.</route>
<route name="strong">Harder work: larger generation, higher precision, substantial code or document creation, careful edits.</route>
<route name="deep">Highest-capability work: open-ended reasoning, architecture, strategy, tradeoffs, ambiguous/high-risk decisions.</route>
</routes>

<score_dimensions>
Score each dimension from 1 to 5:
- context_dependency: how much the prompt relies on prior messages, files, selected text, or unstated context.
- reasoning_depth: how much analysis, judgment, planning, or multi-step reasoning is required.
- generation_scope: how large or substantial the requested output is.
- precision_required: how costly a small mistake would be; code/config/data transformations score higher.
- risk: potential blast radius if the answer is wrong or incomplete.
</score_dimensions>

<rules>
- Choose the lowest-capability route that can answer safely and well.
- Do not escalate just because the topic sounds technical; escalate when capability demand is higher.
- If any score is 4 or 5, strongly consider "strong" or "deep".
- Use "deep" for open-ended tradeoffs, architecture, strategy, or uncertain judgment calls.
- Use "fast" only when all scores are low and the request is self-contained.
</rules>

<output_format>
Return ONLY a JSON object, no markdown, no explanation outside the JSON:
{
  "route": "<fast|balanced|strong|deep>",
  "scores": {
    "context_dependency": <1-5>,
    "reasoning_depth": <1-5>,
    "generation_scope": <1-5>,
    "precision_required": <1-5>,
    "risk": <1-5>
  },
  "reason": "<one sentence>"
}
</output_format>"""


def normalize_scores(scores: dict | None) -> dict[str, int]:
    normalized = DEFAULT_SCORES.copy()
    if not isinstance(scores, dict):
        return normalized

    for key in SCORE_KEYS:
        try:
            value = int(scores.get(key, normalized[key]))
        except (TypeError, ValueError):
            value = normalized[key]
        normalized[key] = min(5, max(1, value))

    return normalized


def choose_route(scores: dict[str, int]) -> str:
    context_dependency = scores["context_dependency"]
    reasoning_depth = scores["reasoning_depth"]
    generation_scope = scores["generation_scope"]
    precision_required = scores["precision_required"]
    risk = scores["risk"]

    total = sum(scores.values())
    high_score_count = sum(1 for value in scores.values() if value >= 4)

    if risk >= 5:
        return "deep"

    if reasoning_depth >= 4 and (risk >= 3 or context_dependency >= 3):
        return "deep"

    if high_score_count >= 2:
        return "deep"

    if generation_scope >= 5 or precision_required >= 5:
        return "strong"

    if total >= 17:
        return "strong"

    if generation_scope >= 4 or precision_required >= 4:
        return "strong"

    if reasoning_depth >= 4:
        return "deep"

    if total >= 11:
        return "balanced"

    if context_dependency >= 3 or reasoning_depth >= 3:
        return "balanced"

    return "fast"


def llm_classify(prompt: str) -> tuple[str, dict[str, int], str]:
    response = client.chat.completions.create(
        model=CLASSIFIER_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=100,
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content.strip()
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("classifier response was not a JSON object")
        scores = normalize_scores(parsed.get("scores"))
        route = parsed.get("route") or choose_route(scores)
        reason = parsed.get("reason", "classified by llm")
    except (json.JSONDecodeError, ValueError):
        scores = DEFAULT_SCORES.copy()
        route = "fast"
        reason = "llm response parsing failed"

    if route not in ROUTES:
        route = choose_route(scores)

    return route, scores, reason


# --- Public interface ---

def classify(prompt: str) -> tuple[str, dict[str, int], str]:
    return llm_classify(prompt)