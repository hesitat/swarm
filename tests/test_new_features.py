"""
Comprehensive tests for all new features.
Tests: persistence, memory, logging, rate_limiter, multi_language.
"""
import json
import os
import shutil
import tempfile
import time
import unittest

# Add parent directory to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from swarm.persistence import ConversationPersistence
from swarm.memory import MemoryStore, AgentMemory
from swarm.logger import ToolLogger, ToolExecutionLog
from swarm.rate_limiter import RateLimiter, RetryHandler


class TestConversationPersistence(unittest.TestCase):
    """Tests for conversation persistence."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.persistence = ConversationPersistence(storage_dir=self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_save_and_load(self):
        """Test saving and loading a conversation."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        self.persistence.save_conversation("test-1", messages, "TestAgent")
        loaded = self.persistence.load_conversation("test-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["conversation_id"], "test-1")
        self.assertEqual(loaded["agent_name"], "TestAgent")
        self.assertEqual(len(loaded["messages"]), 2)

    def test_load_nonexistent(self):
        """Test loading a conversation that doesn't exist."""
        result = self.persistence.load_conversation("nonexistent")
        self.assertIsNone(result)

    def test_list_conversations(self):
        """Test listing all saved conversations."""
        self.persistence.save_conversation("conv-1", [{"role": "user", "content": "A"}], "Agent1")
        self.persistence.save_conversation("conv-2", [{"role": "user", "content": "B"}], "Agent2")
        convs = self.persistence.list_conversations()
        self.assertEqual(len(convs), 2)

    def test_delete_conversation(self):
        """Test deleting a conversation."""
        self.persistence.save_conversation("to-delete", [{"role": "user", "content": "X"}], "Agent")
        result = self.persistence.delete_conversation("to-delete")
        self.assertTrue(result)
        self.assertIsNone(self.persistence.load_conversation("to-delete"))

    def test_delete_nonexistent(self):
        """Test deleting a conversation that doesn't exist."""
        result = self.persistence.delete_conversation("nonexistent")
        self.assertFalse(result)

    def test_unicode_support(self):
        """Test saving conversations with unicode characters."""
        messages = [
            {"role": "user", "content": "你好世界"},
            {"role": "assistant", "content": "こんにちは"},
        ]
        self.persistence.save_conversation("unicode-test", messages, "UnicodeAgent")
        loaded = self.persistence.load_conversation("unicode-test")
        self.assertEqual(loaded["messages"][0]["content"], "你好世界")


class TestMemoryStore(unittest.TestCase):
    """Tests for the memory store."""

    def setUp(self):
        self.store = MemoryStore()

    def test_set_and_get(self):
        """Test basic set and get operations."""
        self.store.set("key1", "value1")
        self.assertEqual(self.store.get("key1"), "value1")

    def test_get_default(self):
        """Test getting a non-existent key returns default."""
        self.assertEqual(self.store.get("missing", "default"), "default")

    def test_ttl_expiration(self):
        """Test that TTL-based expiration works."""
        self.store.set("temp", "value", ttl_seconds=1)
        self.assertEqual(self.store.get("temp"), "value")
        time.sleep(1.1)
        self.assertIsNone(self.store.get("temp"))

    def test_delete(self):
        """Test deleting a key."""
        self.store.set("key", "value")
        self.assertTrue(self.store.delete("key"))
        self.assertIsNone(self.store.get("key"))

    def test_keys(self):
        """Test listing all keys."""
        self.store.set("a", 1)
        self.store.set("b", 2)
        keys = self.store.keys()
        self.assertIn("a", keys)
        self.assertIn("b", keys)

    def test_clear(self):
        """Test clearing all memory."""
        self.store.set("a", 1)
        self.store.set("b", 2)
        self.store.clear()
        self.assertEqual(len(self.store.keys()), 0)


class TestAgentMemory(unittest.TestCase):
    """Tests for the agent memory system."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.memory = AgentMemory("test_agent", storage_dir=self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_short_term_memory(self):
        """Test short-term memory operations."""
        self.memory.remember("mood", "happy", persistent=False)
        self.assertEqual(self.memory.recall("mood"), "happy")

    def test_long_term_memory(self):
        """Test long-term persistent memory."""
        self.memory.remember("name", "Alice", persistent=True)
        self.assertEqual(self.memory.recall("name"), "Alice")

    def test_long_term_persistence(self):
        """Test that long-term memory survives reload."""
        self.memory.remember("saved_key", "saved_value", persistent=True)
        # Create a new memory instance (simulates restart)
        memory2 = AgentMemory("test_agent", storage_dir=self.test_dir)
        self.assertEqual(memory2.recall("saved_key"), "saved_value")

    def test_short_term_priority(self):
        """Test that short-term memory takes priority over long-term."""
        self.memory.remember("key", "long_value", persistent=True)
        self.memory.remember("key", "short_value", persistent=False)
        self.assertEqual(self.memory.recall("key"), "short_value")

    def test_forget(self):
        """Test forgetting memories."""
        self.memory.remember("temp", "value", persistent=False)
        self.memory.forget("temp", persistent=False)
        self.assertIsNone(self.memory.recall("temp"))

    def test_context_summary(self):
        """Test generating context summary."""
        self.memory.remember("lang", "Python", persistent=True)
        self.memory.remember("task", "testing", persistent=False)
        summary = self.memory.get_context_summary()
        self.assertIn("Python", summary)
        self.assertIn("testing", summary)

    def test_clear_short_term(self):
        """Test clearing short-term memory."""
        self.memory.remember("a", 1, persistent=False)
        self.memory.remember("b", 2, persistent=True)
        self.memory.clear_short_term()
        self.assertIsNone(self.memory.recall("a"))
        self.assertEqual(self.memory.recall("b"), 2)


class TestToolLogger(unittest.TestCase):
    """Tests for tool execution logging."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.logger = ToolLogger(log_dir=self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_log_execution(self):
        """Test logging a tool execution."""
        log = self.logger.start_execution("test_tool", {"arg": "value"}, "TestAgent")
        self.logger.finish_execution(log, result="success")
        self.assertEqual(len(self.logger.logs), 1)
        self.assertTrue(self.logger.logs[0].success)

    def test_log_error(self):
        """Test logging a failed execution."""
        log = self.logger.start_execution("fail_tool", {}, "TestAgent")
        self.logger.finish_execution(log, error="Something went wrong")
        self.assertFalse(self.logger.logs[0].success)

    def test_metrics(self):
        """Test aggregated metrics."""
        for i in range(5):
            log = self.logger.start_execution("tool_a", {}, "Agent")
            self.logger.finish_execution(log, result="ok")
        log = self.logger.start_execution("tool_b", {}, "Agent")
        self.logger.finish_execution(log, error="fail")

        metrics = self.logger.get_metrics()
        self.assertEqual(metrics["tool_a"]["call_count"], 5)
        self.assertEqual(metrics["tool_a"]["success_rate"], 100.0)
        self.assertEqual(metrics["tool_b"]["error_count"], 1)

    def test_export_logs(self):
        """Test exporting logs to file."""
        log = self.logger.start_execution("export_tool", {}, "Agent")
        self.logger.finish_execution(log, result="done")
        filepath = self.logger.export_logs("test_export.json")
        self.assertTrue(os.path.exists(filepath))
        with open(filepath, "r") as f:
            data = json.load(f)
        self.assertEqual(data["total_executions"], 1)

    def test_recent_logs(self):
        """Test getting recent logs."""
        for i in range(15):
            log = self.logger.start_execution(f"tool_{i}", {}, "Agent")
            self.logger.finish_execution(log, result="ok")
        recent = self.logger.get_recent_logs(5)
        self.assertEqual(len(recent), 5)


class TestRateLimiter(unittest.TestCase):
    """Tests for rate limiting."""

    def test_basic_rate_limiting(self):
        """Test that rate limiter allows requests within limit."""
        limiter = RateLimiter(max_requests=5, time_window=1)
        for _ in range(5):
            limiter.acquire()  # Should not block
        self.assertEqual(len(limiter._timestamps), 5)

    def test_stats(self):
        """Test rate limiter statistics."""
        limiter = RateLimiter(max_requests=10, time_window=60)
        for _ in range(3):
            limiter.acquire()
        stats = limiter.get_stats()
        self.assertEqual(stats["max_requests"], 10)


class TestRetryHandler(unittest.TestCase):
    """Tests for retry mechanism."""

    def test_success_on_first_try(self):
        """Test function that succeeds on first attempt."""
        handler = RetryHandler(max_retries=3)
        result = handler.execute_with_retry(lambda: "success")
        self.assertEqual(result, "success")

    def test_success_after_retries(self):
        """Test function that fails then succeeds."""
        handler = RetryHandler(max_retries=3, base_delay=0.01)
        attempt = [0]

        def flaky_func():
            attempt[0] += 1
            if attempt[0] < 3:
                raise ValueError("Not yet")
            return "done"

        result = handler.execute_with_retry(flaky_func)
        self.assertEqual(result, "done")
        self.assertEqual(handler._total_retries, 2)

    def test_max_retries_exceeded(self):
        """Test that exception is raised after max retries."""
        handler = RetryHandler(max_retries=2, base_delay=0.01)

        def always_fail():
            raise ValueError("Always fails")

        with self.assertRaises(ValueError):
            handler.execute_with_retry(always_fail)

    def test_retry_stats(self):
        """Test retry handler statistics."""
        handler = RetryHandler(max_retries=2, base_delay=0.01)
        counter = [0]

        def fail_twice():
            counter[0] += 1
            if counter[0] <= 2:
                raise ValueError("fail")
            return "ok"

        handler.execute_with_retry(fail_twice)
        stats = handler.get_stats()
        self.assertEqual(stats["total_retries"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
