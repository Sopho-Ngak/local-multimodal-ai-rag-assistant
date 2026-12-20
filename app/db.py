"""
Using psycopg_pool with pgvector registered so Python lists/NumPy arrays automatically map to PostgreSQL vector(768) 
and vector(512) columns:
"""

import atexit

from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool
from app.config import settings


def configure_connection(conn):
    register_vector(conn)


pool = ConnectionPool(
    conninfo=settings.database_url,
    min_size=1,
    max_size=10,
    configure=configure_connection,
    open=True,
)

atexit.register(pool.close)