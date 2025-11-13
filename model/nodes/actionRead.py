# actionRead.py
from typing import Any, Dict, List
from sqlalchemy.engine import Engine
from model.db.engine import engine
from model.state import AgentState
from model.db.helpers import (
    _safe_table,
    _sanitize_field,
    _build_conditions,
    _build_order_by,
    _execute,
)
import json

def db_read(entity_state: Dict[str, Any], engine: Engine) -> List[Dict[str, Any]]:
    """
    Build SELECT using return_fields (or *) plus conditions, limit, offset, order_by.
    Returns list[dict] (rows).
    """
    entity = entity_state.get("entity_name")
    if not entity:
        raise ValueError("entity_name required")
    table = _safe_table(entity)
    return_fields = entity_state.get("return_fields")
    if return_fields:
        if not isinstance(return_fields, list) or len(return_fields) == 0:
            raise ValueError("return_fields must be a non-empty list")
        cols = []
        for f in return_fields:
            _sanitize_field(f)
            cols.append(f)
        select_cols = ", ".join(cols)
    else:
        select_cols = "*"

    params: Dict[str, Any] = {}
    where_frag = _build_conditions(entity_state.get("conditions"), params)
    sql = f"SELECT {select_cols} FROM {table}"
    if where_frag:
        sql += " WHERE " + where_frag

    ob = _build_order_by(entity_state.get("order_by"))
    if ob:
        sql += " ORDER BY " + ob

    if isinstance(entity_state.get("limit"), int):
        sql += " LIMIT :_limit"
        params["_limit"] = entity_state["limit"]
    if isinstance(entity_state.get("offset"), int):
        sql += " OFFSET :_offset"
        params["_offset"] = entity_state["offset"]

    res = _execute(engine, sql, params)
    return [dict(r) for r in res.mappings().all()]


def read_node(state: AgentState) -> AgentState:
    """This node deletes an entity"""
    if (state["counter"] < len(state['entities'])):
        entity = state['entities'][state["counter"]]
        db_read(entity, engine)
        state["counter"] += 1
    return state