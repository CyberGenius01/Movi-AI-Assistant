# model/nodes/entityDiscovery.py
from typing import Any, Dict, List, Optional
import json
import re
import traceback

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from model.state import AgentState

# ---------- Configuration ----------
# change to whichever huggingface model you want (must support text generation)
model_path = "gpt2"  # example placeholder; replace with your generation-capable model
device_map = "auto"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# ---------- Allowed schema values (from your TypedDict) ----------
ALLOWED_ATTRIBUTES = {
    # Stops
    "stopId", "stopName", "latitude", "longitude",
    # Paths
    "pathId", "pathName",
    # PathStops
    "stopOrder",
    # Routes
    "routeId", "routeName", "shiftTime", "direction", "startPoint", "endPoint", "status",
    # Vehicles
    "vehicleId", "licensePlate", "type", "capacity",
    # Drivers
    "driverId", "aadhaarNumber", "name", "contact",
    # DailyTrips
    "tripId", "displayName", "BookingPercent", "liveStatus",
    # Deployments
    "deployId",
}

ALLOWED_OPERATORS = [
    '=', '!=', '<', '<=', '>', '>=',
    'IN', 'NOT IN', 'LIKE', 'BETWEEN',
    'IS NULL', 'IS NOT NULL'
]

ALLOWED_CONJUNCTIONS = ['AND', 'OR']

ALLOWED_ENTITY_NAMES = ['Stops', 'Paths', 'Routes', 'Vehicles', 'Drivers', 'DailyTrips', 'Deployments']

ALLOWED_ACTIONS = ['create', 'update', 'read', 'delete']

ALLOWED_ORDER_DIRECTIONS = ['ASC', 'DESC']

# ---------- Load model (defensive) ----------
# Note: loading large models can be slow / memory-heavy. Adjust model_path/device_map/dtype as needed.
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device_map,
        torch_dtype=dtype,
        trust_remote_code=True
    )
    device = next(model.parameters()).device
except Exception as e:
    # If model load fails at import time, keep placeholders and defer errors until used.
    print("WARN: failed to load model at import time:", repr(e))
    tokenizer = None
    model = None
    device = torch.device("cpu")

# ---------- Utility functions ----------
def _safe_get(seq, idx, default=None):
    """Return seq[idx] if valid index; else default."""
    try:
        return seq[idx]
    except Exception:
        return default

def _extract_json_block(text: str) -> Optional[str]:
    """
    Attempt to extract the first JSON array or object from text.
    Uses a simple balanced-brace heuristic to avoid greedy regex capture.
    """
    if not text:
        return None

    # Find first '[' or '{'
    start = None
    for i, ch in enumerate(text):
        if ch in ('[', '{'):
            start = i
            start_char = ch
            break
    if start is None:
        return None

    # find matching closing bracket using simple stack
    stack = []
    pairs = {'{': '}', '[': ']'}
    for j in range(start, len(text)):
        ch = text[j]
        if ch == start_char and not stack:
            stack.append(ch)
        elif ch in ('{', '['):
            stack.append(ch)
        elif ch in ('}', ']'):
            if not stack:
                # unbalanced, abort
                return None
            top = stack.pop()
            if pairs.get(top) != ch:
                # mismatched, continue (best-effort)
                continue
            if not stack:
                # matched the outermost
                return text[start:j+1]
    # fallback: try regex greedy (less safe)
    m = re.search(r'(\[.*\]|\{.*\})', text, flags=re.DOTALL)
    if m:
        return m.group(1)
    return None

def _safe_json_load(text: str) -> Any:
    """
    Try parse JSON, with small fixes if model uses single quotes or trailing commas.
    """
    fixed = text.strip()
    fixed = fixed.replace("\t", " ")
    # Heuristics: convert single quotes to double quotes when likely JSON
    # Note: This is imperfect. We try a few cleanups then json.loads.
    try:
        return json.loads(fixed)
    except Exception:
        # Try gentle fixes
        try:
            # convert single quotes to double quotes (naive)
            t = re.sub(r"'", '"', fixed)
            # remove trailing commas
            t = re.sub(r",\s*([}\]])", r"\1", t)
            return json.loads(t)
        except Exception as e:
            # rethrow original for caller to handle
            raise e

def _validate_and_normalize_entity(e: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure entity dict follows allowed fields & value types; drop/normalize invalid items.
    Conservative: if a field is invalid it is removed but the rest is kept.
    """
    out: Dict[str, Any] = {}
    # action
    action = e.get("action")
    if action in ALLOWED_ACTIONS:
        out["action"] = action

    # entity_name
    en = e.get("entity_name")
    if en in ALLOWED_ENTITY_NAMES:
        out["entity_name"] = en

    # entity_attributes (dict)
    entity_attributes = e.get("entity_attributes")
    if isinstance(entity_attributes, dict):
        filtered = {k: v for k, v in entity_attributes.items() if k in ALLOWED_ATTRIBUTES}
        if filtered:
            out["entity_attributes"] = filtered

    # entity_values (list of dicts)
    ev = e.get("entity_values")
    if isinstance(ev, list):
        filtered_list = []
        for item in ev:
            if isinstance(item, dict):
                filtered_list.append({k: v for k, v in item.items() if k in ALLOWED_ATTRIBUTES})
        if filtered_list:
            out["entity_values"] = filtered_list

    # conditions (list)
    conds = e.get("conditions")
    if isinstance(conds, list):
        goodconds = []
        for c in conds:
            if not isinstance(c, dict):
                continue
            field = c.get("field")
            operator = c.get("operator")
            if field in ALLOWED_ATTRIBUTES and operator in ALLOWED_OPERATORS:
                sanitized = {"field": field, "operator": operator}
                if "value" in c:
                    sanitized["value"] = c["value"]
                if "values" in c and isinstance(c["values"], list):
                    sanitized["values"] = c["values"]
                conj = c.get("conjunction")
                if conj in ALLOWED_CONJUNCTIONS:
                    sanitized["conjunction"] = conj
                if isinstance(c.get("negate"), bool):
                    sanitized["negate"] = c["negate"]
                goodconds.append(sanitized)
        if goodconds:
            out["conditions"] = goodconds

    # return_fields
    rf = e.get("return_fields")
    if isinstance(rf, list):
        rf_filtered = [f for f in rf if f in ALLOWED_ATTRIBUTES]
        if rf_filtered:
            out["return_fields"] = rf_filtered

    # limit, offset
    if isinstance(e.get("limit"), int):
        out["limit"] = e["limit"]
    if isinstance(e.get("offset"), int):
        out["offset"] = e["offset"]

    # order_by
    ob = e.get("order_by")
    if isinstance(ob, list):
        ob_filtered = []
        for o in ob:
            if isinstance(o, dict) and o.get("field") in ALLOWED_ATTRIBUTES and o.get("direction") in ALLOWED_ORDER_DIRECTIONS:
                ob_filtered.append({"field": o["field"], "direction": o["direction"]})
        if ob_filtered:
            out["order_by"] = ob_filtered

    # entity id fields: keep if present and allowed
    for k in ("id", "entity_id"):
        if k in e:
            out[k] = e[k]

    return out

# ---------- Prompt template ----------
PROMPT_TEMPLATE = """
You are an assistant that converts user *intents* into a list of EntityState JSON objects.
Each EntityState must match this schema (only keys shown; omit keys that are not applicable):

- action: one of ["create","update","read","delete"]
- entity_name: one of ["Stops","Paths","Routes","Vehicles","Drivers","DailyTrips","Deployments"]
- entity_attributes: optional object mapping allowed attribute names to example values (attributes set below)
- entity_values: optional list of objects each mapping allowed attributes to values (for bulk create)
- conditions: optional list of objects with keys:
    - field: allowed attribute name
    - operator: one of [{operators}]
    - value: single value (optional)
    - values: list of values (optional)
    - conjunction: "AND" or "OR" (optional, used to chain)
    - negate: boolean (optional)
- return_fields: optional list of allowed attribute names
- limit: optional integer
- offset: optional integer
- order_by: optional list of objects {{"field": "<attribute>", "direction": "ASC"|"DESC"}}

Allowed attribute names: {attributes}

Important output rules:
1. OUTPUT must be a single valid JSON array of EntityState objects (e.g. [{{ ... }}, {{ ... }}]).
2. Do NOT output any explanatory text, only the JSON array.
3. Use only allowed attribute names and allowed operators. Omit any unknown fields.
4. Be concise and realistic: produce meaningful conditions or attributes where appropriate.
5. If a user intent is ambiguous, produce a reasonable conservative mapping (prefer read queries).

Now convert the following user intents into EntityState objects. Intents:
{intents}

Produce only the JSON array.
""".strip()

# ---------- Main function ----------
def discover_entities_from_intents(user_intents: List[str]) -> List[Dict]:
    """
    Given a list of short user intent strings, call the model to generate a JSON list
    of EntityState objects. Returns a list of validated EntityState dicts.
    This version is defensive: it catches generation/parsing errors and returns [] on failure.
    """
    if not user_intents:
        return []

    if tokenizer is None or model is None:
        print("WARN: tokenizer/model not available; returning []. Provide a valid model_path or mock for testing.")
        return []

    prompt = PROMPT_TEMPLATE.format(
        attributes=", ".join(sorted(ALLOWED_ATTRIBUTES)),
        operators=", ".join(ALLOWED_OPERATORS),
        intents="\n".join(f"- {i}" for i in user_intents)
    )

    # Tokenize and prepare inputs
    try:
        inputs = tokenizer(prompt, return_tensors="pt")
    except Exception as e:
        print("ERROR: tokenizer failed:", repr(e))
        return []

    # Ensure device alignment
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) if hasattr(v, "to") else v for k, v in inputs.items()}

    # Ensure pad token exists (GPT2 often lacks pad_token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.eos_token_id

    # Compute safe max_new_tokens to avoid exceeding model position embeddings
    seq_len = inputs["input_ids"].size(1)
    max_pos = getattr(model.config, "max_position_embeddings", getattr(tokenizer, "model_max_length", 1024))
    requested_new = 512
    max_new = max(1, min(requested_new, max_pos - seq_len - 1))
    if max_new < requested_new:
        print(f"WARN: Truncating requested new tokens from {requested_new} -> {max_new} (seq_len={seq_len}, max_pos={max_pos})")

    # Run generation (defensive)
    try:
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=False,  # safer in sharded / mixed setups
            )
    except Exception as e:
        print("ERROR during model.generate():", repr(e))
        traceback.print_exc()
        # print helpful diagnostics
        try:
            print("Diagnostics: input_ids.shape =", inputs["input_ids"].shape, "model_max_pos =", max_pos)
        except Exception:
            pass
        torch.cuda.empty_cache()
        return []

    # Decode output and strip prompt prefix if repeated
    try:
        seq = gen[0] if isinstance(gen, (list, tuple)) and len(gen) > 0 else gen
        output = tokenizer.decode(seq, skip_special_tokens=True)
    except Exception as e:
        print("ERROR decoding generation:", repr(e))
        return []

    if output.startswith(prompt):
        generated = output[len(prompt):].strip()
    else:
        generated = output.strip()

    # Try to extract JSON block
    json_block = _extract_json_block(generated)
    if not json_block:
        idx = generated.find('[')
        if idx >= 0:
            json_block = generated[idx:]
        else:
            print("WARN: Model did not return a JSON array/object. Raw output preview:\n", generated[:1000])
            return []

    # Try parsing
    try:
        parsed = _safe_json_load(json_block)
    except Exception as ex:
        print("WARN: Failed to parse JSON from model output:", repr(ex))
        print("Raw generated (truncated):", generated[:1000])
        return []

    # Normalize to list
    if isinstance(parsed, dict):
        parsed = [parsed]

    if not isinstance(parsed, list):
        print("WARN: Parsed JSON is not a list; type:", type(parsed))
        return []

    # Validate & normalize each entity
    normalized = []
    for e in parsed:
        if not isinstance(e, dict):
            continue
        norm = _validate_and_normalize_entity(e)
        if norm:
            normalized.append(norm)

    return normalized

# ---------- Node functions ----------
def entity_discovery_node(state: AgentState) -> AgentState:
    """
    This node resolves the entities into state['entities'].
    Defensive: if discovery fails, sets state['entities'] = [] and records an error message.
    """
    try:
        intents = state.get('user_intents', [])
        if isinstance(intents, str):
            intents = [intents]
        if not isinstance(intents, list):
            intents = []
        entities = discover_entities_from_intents(intents)
        if not isinstance(entities, list):
            entities = []
        state["entities"] = entities
        state.pop("entity_discovery_error", None)
    except Exception as e:
        state["entities"] = []
        state["entity_discovery_error"] = str(e)
        print("ERROR in entity_discovery_node:", repr(e))
    return state

def curd_operation(state: AgentState) -> str:
    """
    Decide what action to perform based on resolved entities and a counter.
    Returns one of 'create','delete','read','update' or 'read' as default.
    """
    entities = state.get("entities", [])
    if not isinstance(entities, list) or len(entities) == 0:
        return 'read'

    counter = state.get("counter", 0)
    try:
        if not isinstance(counter, int):
            counter = int(counter)
    except Exception:
        counter = 0

    if counter < 0 or counter >= len(entities):
        print(f"WARN: counter {counter} out of range (len={len(entities)}). Using 0.")
        counter = 0
        state["counter"] = 0

    ent = entities[counter] if isinstance(entities[counter], dict) else {}
    action = ent.get("action")
    if action == 'create':
        return 'create'
    elif action == 'delete':
        return 'delete'
    elif action == 'read':
        return 'read'
    elif action == 'update':
        return 'update'
    else:
        print(f"WARN: unknown or missing action {action!r} at entities[{counter}]")
        return 'read'
