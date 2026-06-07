"""
Conversation persistence module for Swarm.
Supports saving and loading conversation history to/from JSON files.
"""
import json
import os
from datetime import datetime
from typing import List, Optional


class ConversationPersistence:
    """Manages saving and loading conversation history."""

    def __init__(self, storage_dir: str = "./conversations"):
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)

    def save_conversation(
        self,
        conversation_id: str,
        messages: List[dict],
        agent_name: str,
        context_variables: dict = None,
    ) -> str:
        """Save a conversation to a JSON file."""
        data = {
            "conversation_id": conversation_id,
            "agent_name": agent_name,
            "timestamp": datetime.now().isoformat(),
            "message_count": len(messages),
            "context_variables": context_variables or {},
            "messages": messages,
        }
        filepath = os.path.join(self.storage_dir, f"{conversation_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return filepath

    def load_conversation(self, conversation_id: str) -> Optional[dict]:
        """Load a conversation from a JSON file."""
        filepath = os.path.join(self.storage_dir, f"{conversation_id}.json")
        if not os.path.exists(filepath):
            return None
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_conversations(self) -> List[dict]:
        """List all saved conversations with metadata."""
        conversations = []
        for filename in os.listdir(self.storage_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(self.storage_dir, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                conversations.append({
                    "conversation_id": data["conversation_id"],
                    "agent_name": data["agent_name"],
                    "timestamp": data["timestamp"],
                    "message_count": data["message_count"],
                })
        conversations.sort(key=lambda x: x["timestamp"], reverse=True)
        return conversations

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a saved conversation."""
        filepath = os.path.join(self.storage_dir, f"{conversation_id}.json")
        if os.path.exists(filepath):
            os.remove(filepath)
            return True
        return False
