from typing import Any, Dict
from model.state import AgentState

def _default_human_list() -> list:
    return []

def _default_ai_list() -> list:
    return []

def _set_default_if_none(state: Dict[str, Any], key: str, default: Any) -> None:
    if key not in state or state[key] is None:
        state[key] = default

def agent_entry_node(state: AgentState) -> AgentState:
    if state is None:
        state = {}  # type: ignore

    _set_default_if_none(state, "user_input", _default_human_list())
    _set_default_if_none(state, "input_mode", "text")
    _set_default_if_none(state, "file", "")

    _set_default_if_none(state, "user_intents", [])
    _set_default_if_none(state, "entities", [])
    _set_default_if_none(state, 'counter', 0)
    _set_default_if_none(state, "consequences", [])

    _set_default_if_none(state, "get_confimation", None)
    _set_default_if_none(state, 'accepted', [])
    _set_default_if_none(state, 'read_out', False)
    _set_default_if_none(state, "summary", _default_ai_list())

    return state


def other_input(state: AgentState) -> AgentState:
    """This is to decide whether image or audio input"""
    if state["input_mode"] == 'audio':
        return 'audio'
    elif state["input_mode"] == 'image':
        return 'image'
    return 'continue'