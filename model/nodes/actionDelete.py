# actionDelete.py
from typing import Any, Dict
from sqlalchemy.engine import Engine
from model.db.engine import engine
from model.state import AgentState
from model.db.helpers import (
    _safe_table,
    _build_conditions,
    _execute,
)

def db_delete(entity_state: Dict[str, Any], engine: Engine) -> Dict[str, Any]:
    """
    Delete rows matching conditions. Returns {"deleted": N}
    """
    entity = entity_state.get("entity_name")
    if not entity:
        raise ValueError("entity_name required")
    table = _safe_table(entity)

    params: Dict[str, Any] = {}
    where_frag = _build_conditions(entity_state.get("conditions"), params)
    if not where_frag:
        raise ValueError("Delete must include conditions (to avoid full-table deletions)")

    sql = f"DELETE FROM {table} WHERE {where_frag}"
    res = _execute(engine, sql, params)
    return {"deleted": res.rowcount if res is not None else 0}

def delete_node(state: AgentState) -> AgentState:
    """This node deletes an entity"""
    if (state["counter"] < len(state['entities'])):
        entity = state['entities'][state["counter"]]
        db_delete(entity, engine)
        state["counter"] += 1
    return state