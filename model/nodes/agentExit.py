# agent_exit.py
from typing import Any, Dict, List, Optional
import os
import json
import logging
from datetime import datetime

from langchain_core.messages import AIMessage  # your project already uses this
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from model.state import AgentState

log = logging.getLogger("agent_exit")
logging.basicConfig(level=logging.INFO)

# Config: choose an HF model via env HF_MODEL (default small safe model)
HF_MODEL = os.environ.get("HF_MODEL", "gpt2")
HF_MAX_TOKENS = int(os.environ.get("HF_MAX_TOKENS", "256"))
HF_TEMPERATURE = float(os.environ.get("HF_TEMPERATURE", "0.2"))

# Minimal safe serializer for AgentState components so prompt stays readable
def _safe_serialize(obj: Any, max_len: int = 6_000) -> str:
    """
    Convert Python objects to compact JSON for embedding in the prompt.
    Truncates long lists/strings to keep prompt small.
    """
    try:
        # Custom trimming for known collections
        if isinstance(obj, list):
            if len(obj) > 50:
                small = obj[:50]
                return json.dumps(small, default=str)[:-1] + f', "...(total {len(obj)})"]'
        # For long strings
        if isinstance(obj, str) and len(obj) > 2000:
            return json.dumps(obj[:2000] + "...(truncated)", default=str)
        return json.dumps(obj, default=str)
    except Exception:
        # Fallback to str()
        s = str(obj)
        if len(s) > max_len:
            return s[:max_len] + "...(truncated)"
        return s

# LLM loader (cached)
_LLM = None
_TOKENIZER = None
_DEVICE = None

def _load_llm(model_name: str = HF_MODEL):
    global _LLM, _TOKENIZER, _DEVICE
    if _LLM is not None and _TOKENIZER is not None:
        return _TOKENIZER, _LLM, _DEVICE
    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        _TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        _LLM = AutoModelForCausalLM.from_pretrained(model_name)
        _LLM.to(_DEVICE)
        # When tokenizer has no pad_token, set it to eos_token to avoid warnings
        if _TOKENIZER.pad_token is None and _TOKENIZER.eos_token is not None:
            _TOKENIZER.pad_token = _TOKENIZER.eos_token
        return _TOKENIZER, _LLM, _DEVICE
    except Exception as exc:
        log.warning("Failed to load LLM '%s': %s", model_name, exc)
        raise

def _generate_summary_with_llm(prompt: str) -> str:
    """
    Generate text from the loaded LLM. Returns the generated text (trimmed).
    """
    try:
        tokenizer, model, device = _load_llm()
    except Exception:
        raise

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=HF_MAX_TOKENS,
            temperature=HF_TEMPERATURE,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(out[0], skip_special_tokens=True)
    # remove the prompt prefix if model echoes it
    if prompt and prompt in generated:
        result = generated.split(prompt, 1)[1].strip()
    else:
        result = generated.strip()
    # clean up whitespace & truncate
    result = " ".join(line.strip() for line in result.splitlines() if line.strip())
    if len(result) > 2000:
        result = result[:2000] + "..."
    return result

def _deterministic_summary(state: Dict[str, Any]) -> str:
    """
    Fallback summary generator if LLM unavailable. Produces a short human-friendly summary.
    """
    intents = state.get("user_intents") or []
    entities = state.get("entities") or []
    consequences = state.get("consequences") or []
    accepted = state.get("accepted") or []
    final = state.get("final") or []

    lines = []
    lines.append(f"Session summary ({datetime.utcnow().isoformat()}Z):")
    lines.append(f"- User intents: {len(intents)} items.")
    if intents:
        lines.append("  * " + "; ".join(intents[:5]) + ("" if len(intents) <= 5 else f" ...(+{len(intents)-5})"))
    lines.append(f"- Entities discovered: {len(entities)}")
    lines.append(f"- Consequence checks run: {len(consequences)}")
    # Summarize consequence highlights (first consequence if exists)
    if consequences:
        c0 = consequences[0]
        issues = []
        if c0.get("driver_conflict"):
            issues.append("driver conflict")
        if c0.get("vehicle_conflict"):
            issues.append("vehicle conflict")
        if c0.get("static_dependency"):
            issues.append(f"static issues ({len(c0.get('static_dependency', []))})")
        if c0.get("bookings_count", 0) > 0:
            issues.append(f"{c0.get('bookings_count')} bookings")
        if issues:
            lines.append("- Key issues detected: " + ", ".join(issues))
        else:
            lines.append("- No immediate issues detected.")
    if final:
        lines.append(f"- Final result set contains {len(final)} items.")
    if accepted:
        lines.append(f"- User accepted decisions: {sum(1 for a in accepted if a)} / {len(accepted)}")
    lines.append("Recommended next step: review consequences and resolve any conflicts found (drivers/vehicles/static).")
    return "\n".join(lines)

# ---------- exported node ----------
def agent_exit_node(state: AgentState) -> AgentState:
    """
    Accepts AgentState-like dict, sends a prompt to LLM (or fallback) and writes a summary AIMessage
    into state['summary'] (list) and returns the updated state.
    """
    if state is None:
        raise ValueError("state is required")

    # Build compact facts for the LLM prompt
    user_msgs = state.get("user_input") or []
    intents = state.get("user_intents") or []
    entities = state.get("entities") or []
    consequences = state.get("consequences") or []
    accepted = state.get("accepted") or []

    prompt_parts: List[str] = []
    prompt_parts.append("You are an assistant that writes concise operational summaries for an agent session.")
    prompt_parts.append("Produce two labelled sections: SUMMARY (1-3 sentences) and ACTIONS (3 short bullet points).")
    prompt_parts.append("")
    prompt_parts.append("SESSION OVERVIEW:")
    prompt_parts.append(f"- timestamp: {datetime.utcnow().isoformat()}Z")
    prompt_parts.append(f"- user messages (count): {len(user_msgs)}")
    if user_msgs:
        # show first 3 user messages (if HumanMessage objects, extract text)
        try:
            sample_msgs = []
            for m in user_msgs[:3]:
                if hasattr(m, "content"):
                    text = getattr(m, "content")
                elif isinstance(m, dict) and "content" in m:
                    text = m["content"]
                else:
                    text = str(m)
                sample_msgs.append(text if len(text) < 500 else text[:500] + "...(truncated)")
            prompt_parts.append("  * recent_user_messages: " + " || ".join(sample_msgs))
        except Exception:
            prompt_parts.append("  * recent_user_messages: (could not serialize)")
    prompt_parts.append(f"- user intents: {_safe_serialize(intents)}")
    prompt_parts.append(f"- discovered entities (count): {len(entities)}")
    if entities:
        # include names/types of first few entities to help LLM
        try:
            ent_sample = []
            for e in entities[:10]:
                en = e.get("entity_name", "<unknown>")
                act = e.get("action", "<unknown>")
                ent_sample.append(f"{en}:{act}")
            prompt_parts.append("  * entity_samples: " + ", ".join(ent_sample))
        except Exception:
            pass

    prompt_parts.append(f"- consequences (count): {len(consequences)}")
    if consequences:
        # include brief facts about first consequence
        try:
            c0 = consequences[0]
            prompt_parts.append("  * consequence_0: " + _safe_serialize({
                "bookings_count": c0.get("bookings_count"),
                "trip_is_scheduled": c0.get("trip_is_scheduled"),
                "driver_conflict": c0.get("driver_conflict"),
                "vehicle_conflict": c0.get("vehicle_conflict"),
                "static_dependency_count": len(c0.get("static_dependency", []))
            }))
        except Exception:
            pass

    prompt_parts.append(f"- accepted flags: {_safe_serialize(accepted)}")
    prompt_parts.append("")
    prompt_parts.append("Instructions for the assistant:")
    prompt_parts.append(" - Provide a short SUMMARY (1-3 sentences) describing overall outcome & risk level.")
    prompt_parts.append(" - Provide ACTIONS as 3 short, prioritized bullet points containing concrete next steps (who/what/how).")
    prompt_parts.append(" - If no immediate action required, SUMMARY should say 'No immediate action required.' and ACTIONS should include a low-priority monitoring step.")
    prompt_parts.append("")
    prompt_parts.append("Now produce the summary and actions based only on the facts above. Be concise.")

    prompt = "\n".join(prompt_parts)

    # Attempt LLM generation; on failure use deterministic fallback
    generated: Optional[str] = None
    try:
        generated = _generate_summary_with_llm(prompt)
    except Exception as exc:
        log.warning("LLM generation failed (%s). Using deterministic fallback. Error: %s", HF_MODEL, exc)
        generated = _deterministic_summary(state)

    if not generated:
        generated = _deterministic_summary(state)

    # Wrap into AIMessage and attach to state.summary (list)
    try:
        ai_msg = AIMessage(content=generated)
    except Exception:
        # If AIMessage constructor isn't available as expected, store dict
        ai_msg = {"role": "assistant", "content": generated}

    # Ensure state has 'summary' list
    if "summary" not in state or not isinstance(state.get("summary"), list):
        state["summary"] = []
    state["summary"].append(ai_msg)

    # Optionally also add a top-level short_summary string
    state["short_summary"] = (generated.split("\n\n")[0] if isinstance(generated, str) else str(generated))

    return state


def read_aloud(state: AgentState) -> AgentState:
    """This check if for reads aloud the summary if needed"""
    user_input = input("Read out? (Yes/No) ")
    state['read_out'] = True if user_input == 'Yes'else False
    if state['read_out'] == True:
        return 'read_aloud'
    return 'end'