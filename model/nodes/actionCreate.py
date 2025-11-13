# actionCreate.py
from typing import Any, Dict
from sqlalchemy.engine import Engine
from model.db.engine import engine
from model.state import AgentState
from model.db.helpers import (
    _safe_table,
    _sanitize_field,
    _execute,
)

def db_create(entity_state: Dict[str, Any], engine: Engine) -> Dict[str, Any]:
    """
    Supports single create via 'entity_attributes' dict OR bulk via 'entity_values' list of dicts.
    Returns {"inserted": N}
    """
    entity = entity_state.get("entity_name")
    if not entity:
        raise ValueError("entity_name required")
    table = _safe_table(entity)

    attrs = entity_state.get("entity_attributes")
    values_list = entity_state.get("entity_values")

    if attrs and values_list:
        raise ValueError("Provide either entity_attributes OR entity_values (bulk), not both")

    if values_list:
        # Bulk insert
        if not isinstance(values_list, list) or len(values_list) == 0:
            raise ValueError("entity_values must be a non-empty list")
        cols = list(values_list[0].keys())
        for c in cols:
            _sanitize_field(c)
        col_sql = ", ".join(cols)
        row_placeholders = []
        all_params: Dict[str, Any] = {}
        for r_idx, row in enumerate(values_list):
            phs = []
            for c in cols:
                pname = f"{c}_r{r_idx}"
                phs.append(":" + pname)
                all_params[pname] = row.get(c)
            row_placeholders.append(f"({', '.join(phs)})")
        sql = f"INSERT INTO {table} ({col_sql}) VALUES " + ", ".join(row_placeholders)
        res = _execute(engine, sql, all_params)
        return {"inserted": res.rowcount if res is not None else 0}
    elif attrs:
        if not isinstance(attrs, dict) or len(attrs) == 0:
            raise ValueError("entity_attributes must be a non-empty dict for single create")
        cols = []
        phs = []
        params: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(attrs.items()):
            _sanitize_field(k)
            cols.append(k)
            pname = f"{k}_c{idx}"
            phs.append(":" + pname)
            params[pname] = v
        sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(phs)})"
        res = _execute(engine, sql, params)
        return {"inserted": res.rowcount if res is not None else 0}
    else:
        raise ValueError("No entity_attributes or entity_values provided for create")

def create_node(state: AgentState) -> AgentState:
    """This node creates an entity"""
    if (state["counter"] < len(state['entities'])):
        entity = state['entities'][state["counter"]]
        db_create(entity, engine)
        state["counter"] += 1
    return state