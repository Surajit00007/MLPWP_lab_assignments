"""
=============================================================================
database.py - User Storage & Management Module
=============================================================================
Purpose:
  This module handles storing and retrieving registered users using SQLite.
  Each user has:
    - User ID (e.g. 'user_01' or student roll number)
    - Full Name (e.g. 'Alex Morgan')
    - 128-dimensional facial embedding vector (saved as JSON text)
    - Path to their saved face photo thumbnail
    - Date and time of registration

Why SQLite?
  SQLite is built into Python (no server installation needed). It saves all
  user records safely into a single local file ('registered_users.db').
=============================================================================
"""

import os
import sqlite3
import json
import datetime
import numpy as np

# Path to the SQLite database file
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "registered_users.db")


def get_connection(db_file=DB_PATH):
    """Opens a connection to the SQLite database file."""
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row  # Allows accessing columns by name like row['name']
    return conn


def init_db(db_file=DB_PATH):
    """
    Creates the 'users' table if it does not exist yet.
    Called automatically before any database operation.
    """
    conn = get_connection(db_file)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            photo_path TEXT,
            registered_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def register_user(user_id, name, embedding, photo_path=None, angles=None, db_file=DB_PATH):
    """
    Registers a new user or updates an existing one.
    Supports both single 128-d embedding and multi-angle 6-pose embeddings.
    
    Parameters:
      user_id (str): Unique identifier for the user.
      name (str): Full name of the user.
      embedding (numpy.ndarray or list): 128-d feature numbers from CNN (or centroid).
      photo_path (str, optional): File path to saved face picture.
      angles (list of numpy.ndarray, optional): 6 distinct angle embeddings.
    """
    init_db(db_file)
    conn = get_connection(db_file)
    cursor = conn.cursor()

    # Determine centroid list
    if isinstance(embedding, np.ndarray):
        centroid_list = embedding.flatten().tolist()
    else:
        centroid_list = list(embedding)

    # If multi-angle list is provided, pack both centroid and individual angles
    if angles is not None and len(angles) > 0:
        angle_lists = [a.flatten().tolist() if isinstance(a, np.ndarray) else list(a) for a in angles]
        payload = {
            "centroid": centroid_list,
            "angles": angle_lists
        }
    else:
        payload = {
            "centroid": centroid_list,
            "angles": [centroid_list]
        }

    emb_json = json.dumps(payload)
    now_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT OR REPLACE INTO users (user_id, name, embedding_json, photo_path, registered_at)
        VALUES (?, ?, ?, ?, ?)
    """, (str(user_id), str(name), emb_json, photo_path, now_timestamp))

    conn.commit()
    conn.close()
    return True


def _parse_embedding_payload(raw_json):
    """
    Helper to parse stored embedding payload.
    Backward-compatible with raw 1D lists as well as multi-angle dictionaries.
    """
    data = json.loads(raw_json)
    if isinstance(data, dict) and "centroid" in data and "angles" in data:
        centroid = np.array(data["centroid"], dtype=np.float32)
        angles = np.array(data["angles"], dtype=np.float32)
        return centroid, angles
    elif isinstance(data, list):
        arr = np.array(data, dtype=np.float32)
        if arr.ndim == 1:
            return arr, np.array([arr], dtype=np.float32)
        else:
            centroid = np.mean(arr, axis=0)
            return centroid, arr
    else:
        arr = np.array(data, dtype=np.float32).flatten()
        return arr, np.array([arr], dtype=np.float32)


def get_user(user_id, db_file=DB_PATH):
    """
    Finds and returns a single user by their user_id.
    Returns a dictionary with 'embedding' (128-d centroid) and 'angles' (multi-pose list).
    """
    init_db(db_file)
    conn = get_connection(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE user_id = ?", (str(user_id),))
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    centroid, angles = _parse_embedding_payload(row["embedding_json"])
    return {
        "user_id": row["user_id"],
        "name": row["name"],
        "embedding": centroid,
        "angles": angles,
        "photo_path": row["photo_path"],
        "registered_at": row["registered_at"]
    }


def get_all_users(db_file=DB_PATH):
    """
    Retrieves all registered users from the database.
    Returns a list of dictionaries with user info, 'embedding' centroid, and 'angles'.
    """
    init_db(db_file)
    conn = get_connection(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users ORDER BY registered_at DESC")
    rows = cursor.fetchall()
    conn.close()

    users = []
    for r in rows:
        centroid, angles = _parse_embedding_payload(r["embedding_json"])
        users.append({
            "user_id": r["user_id"],
            "name": r["name"],
            "embedding": centroid,
            "angles": angles,
            "photo_path": r["photo_path"],
            "registered_at": r["registered_at"]
        })
    return users


def delete_user(user_id, db_file=DB_PATH):
    """
    Deletes a user record and their saved reference image from disk.
    """
    init_db(db_file)
    user = get_user(user_id, db_file)
    if user and user.get("photo_path") and os.path.exists(user["photo_path"]):
        try:
            os.remove(user["photo_path"])
        except Exception:
            pass

    conn = get_connection(db_file)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users WHERE user_id = ?", (str(user_id),))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def count_users(db_file=DB_PATH):
    """Returns the total number of registered users."""
    init_db(db_file)
    conn = get_connection(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users")
    count = cursor.fetchone()[0]
    conn.close()
    return count


if __name__ == "__main__":
    init_db()
    print("=" * 50)
    print("  DATABASE STATUS")
    print("=" * 50)
    print(f"Database file: {DB_PATH}")
    print(f"Total enrolled users: {count_users()}")
    for u in get_all_users():
        print(f" - ID: {u['user_id']} | Name: {u['name']} | Enrolled: {u['registered_at']}")
    print("=" * 50)
