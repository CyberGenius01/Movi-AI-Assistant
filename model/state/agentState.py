from typing import Any, Optional, TypedDict, List, Literal, Dict
from langchain_core.messages import HumanMessage, AIMessage

AttributeName = Literal[
    # Stops
    "stopId", "stopName", "latitude", "longitude",
    # Paths
    "pathId", "pathName",
    # PathStops (composite keys/relation)
    "stopOrder",
    # Routes
    "routeId", "routeName", "shiftTime", "direction", "startPoint", "endPoint", "status",
    # Vehicles
    "vehicleId", "licensePlate", "type", "capacity",
    # Drivers
    "driverId", "aadhaarNumber", "name", "contact",
    # DailyTrips
    "tripId", "displayName", "BookingPercent", "liveStatus",
    # Deployments
    "deployId"
]

class ConditionState(TypedDict, total=False):
    field: AttributeName
    operator: Literal[
        '=', '!=', '<', '<=', '>', '>=',
        'IN', 'NOT IN', 'LIKE', 'BETWEEN',
        'IS NULL', 'IS NOT NULL'
    ]
    value: Any
    values: List[Any]
    conjunction: Literal['AND', 'OR']
    negate: bool

class OrderByItem(TypedDict):
    field: AttributeName
    direction: Literal['ASC', 'DESC']

class EntityState(TypedDict, total=False):
    action: Literal['create', 'update', 'read', 'delete']
    entity_name: Literal['Stops', 'Paths', 'Routes', 'Vehicles', 'Drivers', 'DailyTrips', 'Deployments']
    entity_attributes: Optional[Dict[AttributeName, Any]]
    entity_values: Optional[List[Dict[AttributeName, Any]]]
    conditions: Optional[List[ConditionState]]
    return_fields: Optional[List[AttributeName]]
    limit: Optional[int]
    offset: Optional[int]
    order_by: Optional[List[OrderByItem]]

class ConsequenceState(TypedDict):
    consequence_exists: bool         # True if ANY impact found
    bookings_count: int              # Booking count
    trip_is_scheduled: bool          # Trip scheduled today?
    trip_sheet_generated: bool       # Trip-sheet already prepared?
    driver_conflict: bool            # Driver double-booked?
    vehicle_conflict: bool           # Vehicle double-booked?
    static_dependency: List[str]     # Routes affected (for static operations)
    impact_summary_text: str         # Auto-generated warning message
 
class AgentState(TypedDict):                   
    user_input: List[HumanMessage] 
    input_mode: Literal['text', 'image', 'audio']
    file: str
    user_intents: List[str]
    entities: List[EntityState]
    counter: int
    consequences: List[ConsequenceState]
    get_confimation: Optional[HumanMessage]    
    accepted: List[bool]
    read_out: bool
    status: Literal['execute', 'abort', 'skip']
    summary: List[AIMessage]