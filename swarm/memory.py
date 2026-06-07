"""
Agent memory system for Swarm.
Provides short-term (conversation-scoped) and long-term (persistent) memory.
"""
import json
import os
from datetime import datetime
from typing import Any, Optional


class MemoryStore:
    """Key-value memory store with TTL support."""

    def __init__(self):
        self._store: dict[str, Any] = {}
        self._timestamps: dict[str, datetime] = {}

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None):
        """Store a value with optional TTL."""
        self._store[key] = {
            "value": value,
            "ttl": ttl_seconds,
            "created_at": datetime.now().isoformat(),
        }
        self._timestamps[key] = datetime.now()

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value, returning default if expired or missing."""
        if key not in self._store:
            return default
        entry = self._store[key]
        if entry["ttl"] is not None:
            created = datetime.fromisoformat(entry["created_at"])
            elapsed = (datetime.now() - created).total_seconds()
            if elapsed > entry["ttl"]:
                self.delete(key)
                return default
        return entry["value"]

    def delete(self, key: str) -> bool:
        """Delete a key from memory."""
        if key in self._store:
            del self._store[key]
            self._timestamps.pop(key, None)
            return True
        return False

    def keys(self) -> list:
        """List all keys (excluding expired ones)."""
        valid_keys = []
        for key in list(self._store.keys()):
            if self.get(key) is not None:
                valid_keys.append(key)
        return valid_keys

    def clear(self):
        """Clear all memory."""
        self._store.clear()
        self._timestamps.clear()

    def to_dict(self) -> dict:
        """Export memory as dictionary."""
        return {k: self.get(k) for k in self.keys()}


class AgentMemory:
    """
    Agent memory system with short-term and long-term storage.

    Short-term memory: conversation-scoped, automatically cleared between conversations.
    Long-term memory: persistent across conversations, saved to disk.
    """

    def __init__(self, agent_name: str, storage_dir: str = "./memory"):
        self.agent_name = agent_name
        self.storage_dir = storage_dir
        self.short_term = MemoryStore()
        self._long_term_file = os.path.join(storage_dir, f"{agent_name}_memory.json")
        self._long_term: dict = self._load_long_term()

    def _load_long_term(self) -> dict:
        """Load long-term memory from disk."""
        os.makedirs(self.storage_dir, exist_ok=True)
        if os.path.exists(self._long_term_file):
            with open(self._long_term_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_long_term(self):
        """Save long-term memory to disk."""
        os.makedirs(self.storage_dir, exist_ok=True)
        with open(self._long_term_file, "w", encoding="utf-8") as f:
            json.dump(self._long_term, f, ensure_ascii=False, indent=2)

    def remember(self, key: str, value: Any, persistent: bool = False):
        """Store a memory. If persistent=True, saves to long-term storage."""
        if persistent:
            self._long_term[key] = {
                "value": value,
                "updated_at": datetime.now().isoformat(),
            }
            self._save_long_term()
        else:
            self.short_term.set(key, value)

    def recall(self, key: str, default: Any = None) -> Any:
        """Recall a memory, checking short-term first, then long-term."""
        # Short-term takes priority
        result = self.short_term.get(key)
        if result is not None:
            return result
        # Fall back to long-term
        if key in self._long_term:
            return self._long_term[key]["value"]
        return default

    def forget(self, key: str, persistent: bool = False):
        """Remove a memory."""
        if persistent:
            if key in self._long_term:
                del self._long_term[key]
                self._save_long_term()
        else:
            self.short_term.delete(key)

    def get_context_summary(self) -> str:
        """Generate a summary of all memories for agent context."""
        lines = []
        short_keys = self.short_term.keys()
        if short_keys:
            lines.append("Short-term memory:")
            for key in short_keys:
                lines.append(f"  - {key}: {self.short_term.get(key)}")
        if self._long_term:
            lines.append("Long-term memory:")
            for key, entry in self._long_term.items():
                lines.append(f"  - {key}: {entry['value']}")
        return "\n".join(lines) if lines else "No memories stored."

    def clear_short_term(self):
        """Clear all short-term memory."""
        self.short_term.clear()
