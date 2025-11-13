# ttsProcessor.py
"""
TTS Processor Node using Hugging Face (primary) with pyttsx3 fallback.

Exports:
    tts_processor_node(state: dict) -> dict

Requirements (choose one or more):
 - transformers >=4.35 (for pipeline("text-to-speech"))
 - soundfile (pip install soundfile) to write WAV files from numpy arrays
 - pyttsx3 (optional fallback)

Environment:
 - HF_TTS_MODEL (opt) : huggingface model repo id for text-to-speech pipeline (default: "microsoft/speecht5_tts")
 - TTS_OUTPUT_DIR (opt) : where to save audio/text files
"""

from typing import Any, Dict, Optional
import os
import uuid
import logging
from datetime import datetime

log = logging.getLogger("ttsProcessor")
logging.basicConfig(level=logging.INFO)

# Configuration
HF_TTS_MODEL = os.environ.get("HF_TTS_MODEL", "microsoft/speecht5_tts")
OUTPUT_DIR = os.environ.get("TTS_OUTPUT_DIR", os.path.join(os.getcwd(), "model", "db", "tts_out"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# limits
MAX_SUMMARY_CHARS = 4000


def _extract_summary_text(state: Dict[str, Any]) -> str:
    summary_list = state.get("summary") or []
    if not isinstance(summary_list, list) or len(summary_list) == 0:
        if isinstance(state.get("short_summary"), str) and state.get("short_summary").strip():
            return state["short_summary"].strip()
        return "No summary available."

    last = summary_list[-1]
    try:
        if hasattr(last, "content"):
            text = getattr(last, "content")
        elif isinstance(last, dict) and "content" in last:
            text = last["content"]
        else:
            text = str(last)
    except Exception:
        text = str(last)

    text = text.strip()
    if not text:
        return "No summary available."

    if len(text) > MAX_SUMMARY_CHARS:
        text = text[:MAX_SUMMARY_CHARS] + " ... (truncated)"
    # normalize whitespace/newlines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[:6]) if lines else text


def _save_wav_from_array(audio_array, sampling_rate: int, out_path: str) -> bool:
    """
    Save numpy array -> wav using soundfile
    """
    try:
        import soundfile as sf
    except Exception as exc:
        log.warning("soundfile not installed: %s", exc)
        return False

    try:
        # audio_array expected shape (n_samples,) or (n_samples, channels)
        sf.write(out_path, audio_array, sampling_rate, subtype="PCM_16")
        return True
    except Exception as exc:
        log.exception("Failed to write wav file: %s", exc)
        return False


def _hf_tts_and_save(text: str, out_path: str) -> Optional[str]:
    """
    Try huggingface pipeline text-to-speech. Returns out_path on success, else None.
    Expected to produce a numpy array and sampling rate or an 'audio' bytes object.
    """
    try:
        # Using transformers pipeline("text-to-speech"). API may vary by transformers version.
        # This code is best-effort and works with recent transformers that implement TTS pipeline.
        from transformers import pipeline
    except Exception as exc:
        log.info("transformers not available or old version: %s", exc)
        return None

    try:
        tts = pipeline("text-to-speech", model=HF_TTS_MODEL)  # may download model on first run
    except Exception as exc:
        log.warning("Failed to construct HF tts pipeline for %s: %s", HF_TTS_MODEL, exc)
        return None

    try:
        output = tts(text)

        # pipeline("text-to-speech") returns either dict or list depending on implementation
        # Common shapes:
        #  - {"wav": np.ndarray, "sampling_rate": 16000}
        #  - {"audio": b"..."}  (raw bytes)
        #  - [ {"wav": ...}, ... ]
        if isinstance(output, list) and len(output) > 0:
            output = output[0]

        if isinstance(output, dict):
            # numpy array + sampling_rate
            if "wav" in output:
                audio_array = output["wav"]
                sr = int(output.get("sampling_rate", 16000))
                ok = _save_wav_from_array(audio_array, sr, out_path)
                return out_path if ok else None
            # bytes
            if "audio" in output:
                audio_bytes = output["audio"]
                try:
                    with open(out_path, "wb") as f:
                        f.write(audio_bytes)
                    return out_path
                except Exception as exc:
                    log.warning("Failed to write audio bytes to file: %s", exc)
                    return None

        # Some pipeline implementations return raw bytes directly
        if isinstance(output, (bytes, bytearray)):
            try:
                with open(out_path, "wb") as f:
                    f.write(output)
                return out_path
            except Exception as exc:
                log.warning("Failed to write raw audio bytes: %s", exc)
                return None

        # Unknown output format
        log.warning("Unexpected HF TTS pipeline output type: %s", type(output))
        return None

    except Exception as exc:
        log.exception("Hugging Face TTS generation failed: %s", exc)
        return None


def _pyttsx3_fallback(text: str, out_path: str) -> Optional[str]:
    """
    Fallback using pyttsx3 (offline). Writes WAV if possible.
    """
    try:
        import pyttsx3
    except Exception as exc:
        log.info("pyttsx3 not available: %s", exc)
        return None

    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 170)
        engine.setProperty("volume", 1.0)
        # Many pyttsx3 drivers support save_to_file -> wav
        engine.save_to_file(text, out_path)
        engine.runAndWait()
        engine.stop()
        if os.path.exists(out_path):
            return out_path
        return None
    except Exception as exc:
        log.exception("pyttsx3 synthesis failed: %s", exc)
        try:
            engine.stop()
        except Exception:
            pass
        return None


def _write_text_fallback(text: str, out_path: str) -> Optional[str]:
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        return out_path
    except Exception as exc:
        log.exception("Failed to write fallback text: %s", exc)
        return None


def tts_processor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reads state['summary'] or state['short_summary'] and produces audio using HF TTS (preferred)
    with pyttsx3 fallback; if both fail, writes a text file.

    Updates state:
      - state['summary_text'] : plain text used for TTS
      - state['tts_file'] : path to generated file
      - state['tts_type'] : mime type (audio/wav or text/plain) or None
      - state['tts_error'] : optional error message
    """
    if state is None:
        raise ValueError("state is required")

    summary_text = _extract_summary_text(state)
    state["summary_text"] = summary_text

    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    uid = uuid.uuid4().hex[:8]
    base = f"summary_{ts}_{uid}"
    wav_path = os.path.join(OUTPUT_DIR, base + ".wav")
    txt_path = os.path.join(OUTPUT_DIR, base + ".txt")

    # 1) Try Hugging Face pipeline
    hf_result = _hf_tts_and_save(summary_text, wav_path)
    if hf_result:
        state["tts_file"] = hf_result
        state["tts_type"] = "audio/wav"
        log.info("Hugging Face TTS succeeded: %s", hf_result)
        return state

    # 2) Try offline pyttsx3 fallback
    p_res = _pyttsx3_fallback(summary_text, wav_path)
    if p_res:
        state["tts_file"] = p_res
        state["tts_type"] = "audio/wav"
        log.info("pyttsx3 fallback succeeded: %s", p_res)
        return state

    # 3) Last-resort: write text fallback
    t_res = _write_text_fallback(summary_text, txt_path)
    if t_res:
        state["tts_file"] = t_res
        state["tts_type"] = "text/plain"
        log.info("Both TTS methods failed; wrote text fallback: %s", t_res)
        return state

    # If reached here, nothing worked
    state["tts_file"] = None
    state["tts_type"] = None
    state["tts_error"] = "All TTS methods failed."
    log.error("Unable to produce TTS output.")
    return state


# Quick CLI smoke-test (only runs when invoked directly)
# if __name__ == "__main__":
#     fake_state = {
#         "summary": [{"content": "System check: 2 driver conflicts detected; immediate reassignment recommended."}],
#         "short_summary": None
#     }
#     out = tts_processor_node(fake_state)
#     print("tts_file:", out.get("tts_file"))
#     print("tts_type:", out.get("tts_type"))
#     print("summary_text:", out.get("summary_text"))
