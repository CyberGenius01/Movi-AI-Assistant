# helpers.py
from typing import Any, Dict, List, Optional
import re
from sqlalchemy import text
from sqlalchemy.engine import Engine, Result

# ---------- Allowed schema ----------
ALLOWED_ATTRIBUTES = {
    "stopId","stopName","latitude","longitude",
    "pathId","pathName","stopOrder",
    "routeId","routeName","shiftTime","direction","startPoint","endPoint","status",
    "vehicleId","licensePlate","type","capacity",
    "driverId","aadhaarNumber","name","contact",
    "tripId","displayName","BookingPercent","liveStatus",
    "deployId",
}

TABLE_NAME_MAP = {
    "Stops": "stops",
    "Paths": "paths",
    "Routes": "routes",
    "Vehicles": "vehicles",
    "Drivers": "drivers",
    "DailyTrips": "daily_trips",
    "Deployments": "deployments",
}

ALLOWED_OPERATORS = {
    '=', '!=', '<', '<=', '>', '>=',
    'IN', 'NOT IN', 'LIKE', 'BETWEEN',
    'IS NULL', 'IS NOT NULL'
}

ALLOWED_ORDER = {'ASC', 'DESC'}


# ---------- Helper: safe table name ----------
def _safe_table(entity_name: str) -> str:
    if entity_name not in TABLE_NAME_MAP:
        raise ValueError(f"Unknown entity_name: {entity_name}")
    return TABLE_NAME_MAP[entity_name]


# ---------- Helper: safe attribute/column ----------
def _sanitize_field(field: str) -> str:
    if field not in ALLOWED_ATTRIBUTES:
        raise ValueError(f"Disallowed attribute: {field}")
    if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', field):
        raise ValueError(f"Unsafe identifier: {field}")
    return field


# ---------- Helper: WHERE builder ----------
def _build_conditions(conditions: Optional[List[Dict[str, Any]]], params: Dict[str, Any]) -> str:
    """
    Build WHERE clause fragment (no leading WHERE).
    Populates params dict with generated parameter names.
    """
    if not conditions:
        return ""

    fragments = []
    param_idx = len(params)

    for i, c in enumerate(conditions):
        if not isinstance(c, dict):
            continue

        field = c.get("field")
        op = (c.get("operator") or "").upper()
        negate = bool(c.get("negate", False))
        conj = c.get("conjunction", "AND").upper()

        if not field or not op:
            continue

        _sanitize_field(field)

        if op not in ALLOWED_OPERATORS:
            raise ValueError(f"Operator not allowed: {op}")

        # Build SQL piece for this condition
        if op in ("IS NULL", "IS NOT NULL"):
            frag = f"{field} {op}"

        elif op in ("IN", "NOT IN"):
            values = c.get("values")
            if not isinstance(values, list) or len(values) == 0:
                raise ValueError("IN operator requires non-empty 'values' list")

            phs = []
            for j, val in enumerate(values):
                pname = f"{field}_in_{i}_{param_idx + j}"
                params[pname] = val
                phs.append(":" + pname)

            frag = f"{field} {op} ({', '.join(phs)})"
            param_idx += len(values)

        elif op == "BETWEEN":
            vals = c.get("values")
            if not isinstance(vals, list) or len(vals) != 2:
                raise ValueError("BETWEEN requires a 'values' list of exactly 2")

            p1 = f"{field}_bt_{i}_1"
            p2 = f"{field}_bt_{i}_2"
            params[p1] = vals[0]
            params[p2] = vals[1]

            frag = f"{field} BETWEEN :{p1} AND :{p2}"
            param_idx += 2

        else:
            # Simple binary operator (=, !=, <, >, LIKE, etc.)
            val = c.get("value")
            if val is None:
                raise ValueError(f"Operator {op} requires 'value'")
            pname = f"{field}_v_{i}"
            params[pname] = val
            frag = f"{field} {op} :{pname}"

        if negate:
            frag = f"NOT ({frag})"

        fragments.append((frag, conj if i < len(conditions) - 1 else None))

    sql_parts = []
    for frag, conj in fragments:
        sql_parts.append(f"({frag})")
        if conj:
            sql_parts.append(conj)

    return " ".join(sql_parts)


# ---------- Helper: ORDER BY builder ----------
def _build_order_by(order_by: Optional[List[Dict[str, str]]]) -> str:
    if not order_by:
        return ""
    parts = []
    for o in order_by:
        field = o.get("field")
        dir_ = (o.get("direction") or "ASC").upper()

        _sanitize_field(field)

        if dir_ not in ALLOWED_ORDER:
            raise ValueError(f"Invalid order direction: {dir_}")

        parts.append(f"{field} {dir_}")

    return ", ".join(parts)


# ---------- Helper: execute SQL safely ----------
def _execute(engine: Engine, sql_text: str, params: Dict[str, Any], write: bool = False) -> Result:
    """
    write=True → wrapped in transaction (for INSERT/UPDATE/DELETE)
    write=False → single read query
    """
    with engine.connect() as conn:
        if write:
            trans = conn.begin()
            try:
                res = conn.execute(text(sql_text), params)
                trans.commit()
                return res
            except Exception:
                trans.rollback()
                raise
        else:
            return conn.execute(text(sql_text), params)
