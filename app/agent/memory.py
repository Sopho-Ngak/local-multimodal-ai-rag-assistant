from app.db import pool


def get_history(session_id: str, limit: int = 6) -> list[tuple[str, str]]:
    """
    Fetches the last `limit` messages for a session_id in chronological order.
    Returns a list of (role, content) tuples suitable for LangChain prompts.
    """
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT role, content
                FROM (
                    SELECT id, role, content
                    FROM chat_messages
                    WHERE session_id = %s
                    ORDER BY id DESC
                    LIMIT %s
                ) recent
                ORDER BY id ASC;
                """,
                (session_id, limit),
            )
            return cur.fetchall()


def save_message(session_id: str, role: str, content: str) -> None:
    """Persists a single user or assistant message."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chat_messages (session_id, role, content)
                VALUES (%s, %s, %s);
                """,
                (session_id, role, content),
            )
            conn.commit()


def clear_session(session_id: str) -> None:
    """Deletes all messages for a given session_id."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM chat_messages WHERE session_id = %s;",
                (session_id,),
            )
            conn.commit()