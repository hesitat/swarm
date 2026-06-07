"""
Tool execution logging and metrics for Swarm.
Tracks all tool calls with timing, results, and error rates.
"""
import json
import os
import time
from collections import defaultdict
from datetime import datetime
from typing import Optional


class ToolExecutionLog:
    """Represents a single tool execution log entry."""

    def __init__(self, tool_name: str, arguments: dict, agent_name: str):
        self.tool_name = tool_name
        self.arguments = arguments
        self.agent_name = agent_name
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        self.result: Optional[str] = None
        self.error: Optional[str] = None
        self.success: bool = False

    def finish(self, result: str = None, error: str = None):
        """Mark the execution as finished."""
        self.end_time = time.time()
        self.result = result
        self.error = error
        self.success = error is None

    @property
    def duration_ms(self) -> float:
        """Duration of execution in milliseconds."""
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "agent_name": self.agent_name,
            "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_time": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None,
            "duration_ms": round(self.duration_ms, 2),
            "result": self.result[:500] if self.result else None,
            "error": self.error,
            "success": self.success,
        }


class ToolLogger:
    """
    Logs and tracks metrics for all tool executions.

    Features:
    - Per-tool call count, success rate, average duration
    - Full execution log with arguments and results
    - Export to JSON for analysis
    """

    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.logs: list[ToolExecutionLog] = []
        self._metrics = defaultdict(lambda: {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "total_duration_ms": 0,
        })

    def start_execution(self, tool_name: str, arguments: dict, agent_name: str) -> ToolExecutionLog:
        """Start logging a tool execution."""
        log = ToolExecutionLog(tool_name, arguments, agent_name)
        self.logs.append(log)
        self._metrics[tool_name]["call_count"] += 1
        return log

    def finish_execution(self, log: ToolExecutionLog, result: str = None, error: str = None):
        """Finish logging a tool execution."""
        log.finish(result=result, error=error)
        metrics = self._metrics[log.tool_name]
        metrics["total_duration_ms"] += log.duration_ms
        if log.success:
            metrics["success_count"] += 1
        else:
            metrics["error_count"] += 1

    def get_metrics(self) -> dict:
        """Get aggregated metrics for all tools."""
        result = {}
        for tool_name, metrics in self._metrics.items():
            count = metrics["call_count"]
            result[tool_name] = {
                "call_count": count,
                "success_count": metrics["success_count"],
                "error_count": metrics["error_count"],
                "success_rate": round(metrics["success_count"] / count * 100, 1) if count > 0 else 0,
                "avg_duration_ms": round(metrics["total_duration_ms"] / count, 2) if count > 0 else 0,
            }
        return result

    def get_recent_logs(self, n: int = 10) -> list:
        """Get the N most recent log entries."""
        return [log.to_dict() for log in self.logs[-n:]]

    def export_logs(self, filename: Optional[str] = None) -> str:
        """Export all logs to a JSON file."""
        if filename is None:
            filename = f"tool_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.log_dir, filename)
        data = {
            "exported_at": datetime.now().isoformat(),
            "total_executions": len(self.logs),
            "metrics": self.get_metrics(),
            "logs": [log.to_dict() for log in self.logs],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return filepath

    def print_summary(self):
        """Print a formatted summary of tool execution metrics."""
        metrics = self.get_metrics()
        print("\n=== Tool Execution Metrics ===")
        print(f"{'Tool Name':<25} {'Calls':<8} {'Success':<10} {'Errors':<8} {'Avg(ms)':<10}")
        print("-" * 65)
        for tool_name, m in metrics.items():
            print(f"{tool_name:<25} {m['call_count']:<8} {m['success_rate']}%{'':<6} {m['error_count']:<8} {m['avg_duration_ms']:<10}")
        print(f"\nTotal executions: {len(self.logs)}")
