# engine.py
from sqlalchemy import create_engine
import urllib

# NOTE: This uses Windows integrated authentication (trusted_connection=yes).
# If you need SQL username/password, replace the query string with user:pass@host/db etc.
#
# Example DSN for local instance Neuralink\SQLEXPRESS, database Movi:
#
#   Driver: ODBC Driver 17 for SQL Server (ensure installed)
#
# If you get connection errors, either:
#  - install the ODBC driver, or
#  - switch to username/password style connection string.

DRIVER = "ODBC Driver 17 for SQL Server"
INSTANCE = r"Neuralink\SQLEXPRESS"
DATABASE = "Movi"

# Build URL-encoded connection string for pyodbc
params = urllib.parse.quote_plus(
    f"DRIVER={{{DRIVER}}};"
    f"SERVER={INSTANCE};"
    f"DATABASE={DATABASE};"
    f"Trusted_Connection=yes;"
)

# sqlalchemy URL
SQLALCHEMY_DATABASE_URL = f"mssql+pyodbc:///?odbc_connect={params}"

# Create engine
# echo=True to see SQL emitted (useful for debugging)
engine = create_engine(SQLALCHEMY_DATABASE_URL, echo=False, future=True)
