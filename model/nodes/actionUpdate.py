# actionUpdate.py
from typing import Any, Dict
from sqlalchemy.engine import Engine
from model.db.engine import engine
from model.state import AgentState
from model.db.helpers import (
    _safe_table,
    _sanitize_field,
    _build_conditions,
    _execute,
)
def db_update(entity_state: Dict[str, Any], engine: Engine) -> Dict[str, Any]:
    """
    Update rows matching conditions using entity_attributes as SET. Returns {"updated": N}
    """
    entity = entity_state.get("entity_name")
    if not entity:
        raise ValueError("entity_name required")
    table = _safe_table(entity)
    attrs = entity_state.get("entity_attributes")
    if not isinstance(attrs, dict) or len(attrs) == 0:
        raise ValueError("entity_attributes (dict) required for update")

    params: Dict[str, Any] = {}
    set_parts = []
    for idx, (k, v) in enumerate(attrs.items()):
        _sanitize_field(k)
        pname = f"{k}_u{idx}"
        set_parts.append(f"{k} = :{pname}")
        params[pname] = v

    where_frag = _build_conditions(entity_state.get("conditions"), params)
    if not where_frag:
        raise ValueError("Update must include conditions (to avoid full-table updates)")

    sql = f"UPDATE {table} SET {', '.join(set_parts)} WHERE {where_frag}"
    res = _execute(engine, sql, params)
    return {"updated": res.rowcount if res is not None else 0}

def update_node(state: AgentState) -> AgentState:
    """This node deletes an entity"""
    if (state["counter"] < len(state['entities'])):
        entity = state['entities'][state["counter"]]
        db_update(entity, engine)
        state["counter"] += 1
    return state