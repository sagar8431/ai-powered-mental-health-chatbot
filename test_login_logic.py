import pandas as pd
import os
from datetime import datetime

USERS_FILE = "data/users.csv"

def _ensure_data_dir():
    os.makedirs("data", exist_ok=True)

def load_users():
    _ensure_data_dir()
    if not os.path.exists(USERS_FILE):
        return pd.DataFrame(columns=["name", "code", "created_at"])
    try:
        return pd.read_csv(USERS_FILE, dtype={"name": str, "code": str})
    except Exception:
        return pd.DataFrame(columns=["name", "code", "created_at"])

def save_user(name: str, code: str) -> bool:
    name = name.strip()
    code = code.strip()
    df = load_users()
    if not df.empty and ((df["name"] == name) & (df["code"] == code)).any():
        return False
    new_row = pd.DataFrame(
        [{"name": name, "code": code, "created_at": datetime.utcnow().isoformat()}]
    )
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(USERS_FILE, index=False)
    return True

def validate_user(name: str, code: str) -> bool:
    name = name.strip()
    code = code.strip()
    df = load_users()
    if df.empty:
        return False
    df["name"] = df["name"].astype(str)
    df["code"] = df["code"].astype(str)
    return ((df["name"] == name) & (df["code"] == code)).any()

# test flow
print("Register testuser/abc", save_user("testuser", "abc"))
print("Validate correct", validate_user("testuser", "abc"))
print("Validate wrong", validate_user("testuser", "wrong"))
print("Register duplicate", save_user("testuser","abc"))
print(load_users())
