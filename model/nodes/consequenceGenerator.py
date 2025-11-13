import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from model.db.engine import engine 
from model.db.scandb import scan_database
from model.state import AgentState
import logging

log = logging.getLogger("scandb")
logging.basicConfig(level=logging.INFO)

# --------------- LLM prompt + generation ---------------
# Uses transformers AutoModelForCausalLM + tokenizer. Provide HF model via env HF_MODEL (default: gpt2).
# If you use a larger remote model you may need trust_remote_code=True and extra device_map config.
HF_MODEL = os.environ.get("HF_MODEL", "gpt2")
HF_MAX_TOKENS = int(os.environ.get("HF_MAX_TOKENS", "200"))
HF_TEMPERATURE = float(os.environ.get("HF_TEMPERATURE", "0.2"))


def _load_llm(model_name: str):
    """
    Loads tokenizer+model. Caches in module globals.
    """
    global _LLM_MODEL, _LLM_TOKENIZER, _LLM_DEVICE
    try:
        _LLM_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _LLM_TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        _LLM_MODEL = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if _LLM_DEVICE == "cuda" else torch.float32)
        _LLM_MODEL.to(_LLM_DEVICE)
        return _LLM_TOKENIZER, _LLM_MODEL, _LLM_DEVICE
    except Exception as exc:
        log.warning("Failed to load model %s: %s", model_name, exc)
        raise


def _generate_impact_summary_with_llm(facts: dict) -> str:
    """
    Generates a short, actionable impact_summary_text using the LLM given facts.
    """
    try:
        tokenizer, model, device = _load_llm(HF_MODEL)
    except Exception:
        return "Unable to load LLM; impact summary not available."

    # Build a concise prompt that explains the structure and asks for a direct warning/summary.
    # The LLM should only produce a short paragraph (<= ~120 words).
    prompt_lines = [
        "You are an operations assistant. Based on the facts below about the database and upcoming trips,",
        "write a concise (1-3 sentences) impact summary/warning that highlights any immediate actions required.",
        "Use plain English. If no immediate action is required, clearly say 'No immediate action required.'",
        "",
        "FACTS:",
        f"- timestamp: {facts.get('timestamp')}",
        f"- bookings_count: {facts.get('bookings_count')}",
        f"- trip_is_scheduled: {facts.get('trip_is_scheduled')}",
        f"- trip_sheet_generated: {facts.get('trip_sheet_generated')}",
        f"- driver_conflict: {facts.get('driver_conflict')}",
    ]

    # Add driver conflict details if present (short)
    if facts.get("driver_conflicts"):
        for d in facts.get("driver_conflicts", [])[:5]:
            prompt_lines.append(f"  * driver {d.get('driverId')} assigned {d.get('cnt')} deployments")

    prompt_lines.extend([
        f"- vehicle_conflict: {facts.get('vehicle_conflict')}",
    ])

    if facts.get("vehicle_conflicts"):
        for v in facts.get("vehicle_conflicts", [])[:5]:
            prompt_lines.append(f"  * vehicle {v.get('vehicleId')} assigned {v.get('cnt')} deployments")

    prompt_lines.append(f"- static_dependency_count: {len(facts.get('static_dependency', []))}")
    if facts.get("static_dependency"):
        prompt_lines.append("  * affected_routes: " + ", ".join(facts.get("static_dependency", [])[:10]))

    prompt_lines.append("")
    prompt_lines.append("Write the impact summary now:")

    prompt = "\n".join(prompt_lines)

    # Tokenize and generate
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=HF_MAX_TOKENS,
            temperature=HF_TEMPERATURE,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(out[0], skip_special_tokens=True)
    # Model output will include the prompt — try to remove it
    if prompt in generated:
        gen_text = generated.split(prompt, 1)[1].strip()
    else:
        # fallback: use last 512 chars
        gen_text = generated.strip()

    # Trim to first paragraph/sentence block
    gen_text = gen_text.strip()
    # limit length
    if len(gen_text) > 800:
        gen_text = gen_text[:800] + "..."

    # sanitize newlines
    gen_text = " ".join(line.strip() for line in gen_text.splitlines() if line.strip())
    return gen_text

def consequence_generator_node(state: AgentState) -> AgentState:
    """This generates consequences """
    # 9) Ask an LLM to write an impact_summary_text from these facts
    facts, consequence_state = scan_database(engine)
    impact_summary_text = _generate_impact_summary_with_llm(facts)

    consequence_state['impact_summary_text'] = impact_summary_text
    state["consequences"] = consequence_state

    return state
