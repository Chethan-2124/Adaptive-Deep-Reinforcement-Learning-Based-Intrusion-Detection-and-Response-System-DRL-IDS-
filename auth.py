"""Module 1: User Authentication and Access Control."""

from typing import Any, Dict, Optional
from werkzeug.security import check_password_hash, generate_password_hash

from database import DatabaseManager


class AuthManager:
    """Handles user registration, password hashing, and role-based authentication."""

    VALID_ROLES = {"admin", "analyst"}

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._ensure_default_admin()

    def _ensure_default_admin(self) -> None:
        if self.db.get_user("admin") is None:
            self.register_user("admin", "admin123", role="admin")

    def register_user(self, username: str, password: str, role: str = "analyst") -> int:
        if not username or not password:
            raise ValueError("Username and password must be non-empty.")
        if role not in self.VALID_ROLES:
            raise ValueError(f"Unsupported role '{role}'. Must be one of {self.VALID_ROLES}.")
        pw_hash = generate_password_hash(password)
        return self.db.create_user(username=username, password_hash=pw_hash, role=role)

    def authenticate(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        if not username or not password:
            return None
        user = self.db.get_user(username)
        if user and check_password_hash(user["password_hash"], password):
            return {
                "user_id": user["user_id"],
                "username": user["username"],
                "role": user["role"],
            }
        return None

    @staticmethod
    def is_authorized(user: Optional[Dict[str, Any]], required_role: str = "analyst") -> bool:
        if not user:
            return False
        if required_role == "analyst":
            return user.get("role") in {"admin", "analyst"}
        if required_role == "admin":
            return user.get("role") == "admin"
        return False
