# scandb.py
from typing import Dict, Any, List
from datetime import datetime
import logging

from sqlalchemy import text
from sqlalchemy.engine import Engine

log = logging.getLogger("scandb")
logging.basicConfig(level=logging.INFO)


# --------------- Helper SQL checks ---------------
def _exists_table(engine: Engine, schema: str, table: str) -> bool:
    q = text(
        "SELECT 1 FROM INFORMATION_SCHEMA.TABLES "
        "WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :table"
    )
    with engine.connect() as conn:
        r = conn.execute(q, {"schema": schema, "table": table}).fetchone()
        return r is not None


def _scalar(engine: Engine, sql: str, params: dict = None) -> Any:
    params = params or {}
    with engine.connect() as conn:
        r = conn.execute(text(sql), params).scalar()
        return r


def _fetchall(engine: Engine, sql: str, params: dict = None) -> List[Dict[str, Any]]:
    params = params or {}
    with engine.connect() as conn:
        res = conn.execute(text(sql), params)
        return [dict(row) for row in res.mappings().all()]


# --------------- DB scan / checks ---------------
def scan_database(engine: Engine) -> Dict[str, Any]:
    """
    Performs a full DB scan (reads only) and computes the ConsequenceState fields.
    Returns a dict matching your ConsequenceState TypedDict.
    """
    # 1) bookings_count: count of deployments
    try:
        bookings_count = int(_scalar(engine, "SELECT COUNT(*) FROM DynamicAssets.Deployments"))
    except Exception as ex:
        log.warning("Failed to count Deployments: %s", ex)
        bookings_count = 0

    # 2) trip_is_scheduled: True if any deployments exist (no date in schema)
    trip_is_scheduled = bookings_count > 0

    # 3) trip_sheet_generated: check for a TripSheets table (heuristic)
    trip_sheet_generated = False
    if _exists_table(engine, "DynamicAssets", "TripSheets"):
        try:
            # if table exists and has rows, assume trip-sheet(s) generated
            cnt = int(_scalar(engine, "SELECT COUNT(*) FROM DynamicAssets.TripSheets"))
            trip_sheet_generated = cnt > 0
        except Exception as ex:
            log.warning("Error checking TripSheets: %s", ex)
            trip_sheet_generated = False

    # 4) driver_conflict: driver appears in >1 deployment (conservative)
    try:
        driver_conflicts = _fetchall(
            engine,
            "SELECT driverId, COUNT(*) AS cnt FROM DynamicAssets.Deployments GROUP BY driverId HAVING COUNT(*) > 1"
        )
        driver_conflict = len(driver_conflicts) > 0
    except Exception as ex:
        log.warning("Driver conflict query failed: %s", ex)
        driver_conflict = False
        driver_conflicts = []

    # 5) vehicle_conflict: vehicle appears in >1 deployment
    try:
        vehicle_conflicts = _fetchall(
            engine,
            "SELECT vehicleId, COUNT(*) AS cnt FROM DynamicAssets.Deployments GROUP BY vehicleId HAVING COUNT(*) > 1"
        )
        vehicle_conflict = len(vehicle_conflicts) > 0
    except Exception as ex:
        log.warning("Vehicle conflict query failed: %s", ex)
        vehicle_conflict = False
        vehicle_conflicts = []

    # 6) static_dependency: list routes that are non-active OR orphaned (path missing)
    static_dependency: List[str] = []
    try:
        # routes marked non-active
        rows_inactive = _fetchall(
            engine,
            "SELECT routeName FROM StaticAssets.Routes WHERE [status] != 'active'"
        )
        static_dependency.extend([r["routeName"] for r in rows_inactive if r.get("routeName")])

        # orphaned routes (pathId missing from paths)
        rows_orphaned = _fetchall(
            engine,
            "SELECT r.routeName FROM StaticAssets.Routes r LEFT JOIN StaticAssets.Paths p ON r.pathId = p.pathId WHERE p.pathId IS NULL"
        )
        static_dependency.extend([r["routeName"] for r in rows_orphaned if r.get("routeName")])
    except Exception as ex:
        log.warning("Static dependency checks failed: %s", ex)

    # de-duplicate
    static_dependency = list(dict.fromkeys(static_dependency))

    # 7) consequence_exists if any of the important flags are true or bookings_count is large.
    #    threshold for 'large' bookings_count is arbitrary — choose 0 -> any deployments means potential impact.
    consequence_exists = any([driver_conflict, vehicle_conflict, len(static_dependency) > 0, bookings_count > 0])

    # 8) build a facts dict for the LLM prompt
    facts = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "bookings_count": bookings_count,
        "trip_is_scheduled": trip_is_scheduled,
        "trip_sheet_generated": trip_sheet_generated,
        "driver_conflict": driver_conflict,
        "driver_conflicts": driver_conflicts,     # raw rows for LLM detail
        "vehicle_conflict": vehicle_conflict,
        "vehicle_conflicts": vehicle_conflicts,
        "static_dependency": static_dependency,
    }

    consequence_state = {
        "consequence_exists": consequence_exists,
        "bookings_count": bookings_count,
        "trip_is_scheduled": trip_is_scheduled,
        "trip_sheet_generated": trip_sheet_generated,
        "driver_conflict": driver_conflict,
        "vehicle_conflict": vehicle_conflict,
        "static_dependency": static_dependency,
        "impact_summary_text": "",
    }
    return facts, consequence_state