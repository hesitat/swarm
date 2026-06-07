"""
Smart Assistant - Integrated example using all new features.
Demonstrates: persistence, memory, logging, rate limiting, multi-language.
"""
import json
import uuid
from swarm import (
    Swarm,
    Agent,
    ConversationPersistence,
    AgentMemory,
    ToolLogger,
    RateLimiter,
    RetryHandler,
)

# Initialize enhanced components
persistence = ConversationPersistence(storage_dir="./conversations")
memory = AgentMemory("smart_assistant", storage_dir="./memory")
tool_logger = ToolLogger(log_dir="./logs")
rate_limiter = RateLimiter(max_requests=30, time_window=60)
retry_handler = RetryHandler(max_retries=3, base_delay=1.0)


# Define tool functions
def search_knowledge(query: str) -> str:
    """Search the knowledge base for information."""
    knowledge_base = {
        "python": "Python is a high-level programming language known for its simplicity.",
        "ai": "Artificial Intelligence (AI) is the simulation of human intelligence by machines.",
        "machine learning": "Machine Learning is a subset of AI that enables systems to learn from data.",
        "deep learning": "Deep Learning uses neural networks with multiple layers to model complex patterns.",
        "nlp": "Natural Language Processing (NLP) enables computers to understand human language.",
    }
    query_lower = query.lower()
    results = []
    for key, value in knowledge_base.items():
        if key in query_lower:
            results.append(value)
    return "\n".join(results) if results else "No relevant information found."


def remember_user_preference(key: str, value: str) -> str:
    """Remember a user preference for future reference."""
    memory.remember(key, value, persistent=True)
    return f"Noted! I'll remember that {key} = {value}"


def get_user_preferences() -> str:
    """Retrieve all stored user preferences."""
    summary = memory.get_context_summary()
    return summary if summary != "No memories stored." else "No preferences stored yet."


def get_conversation_stats() -> str:
    """Get statistics about the current session."""
    metrics = tool_logger.get_metrics()
    stats = {
        "tools_used": len(metrics),
        "total_calls": sum(m["call_count"] for m in metrics.values()),
        "memories": len(memory.short_term.keys()) + len(memory._long_term),
    }
    return json.dumps(stats, indent=2)


# Create the smart assistant agent
smart_assistant = Agent(
    name="SmartAssistant",
    instructions="""You are a helpful AI assistant with the following capabilities:

1. Answer questions using your knowledge base
2. Remember user preferences for future conversations
3. Track conversation statistics

Always be helpful, accurate, and friendly. Use the available tools when appropriate.
When the user asks you to remember something, use remember_user_preference.
When asked about preferences, use get_user_preferences.""",
    functions=[
        search_knowledge,
        remember_user_preference,
        get_user_preferences,
        get_conversation_stats,
    ],
)


def run_smart_assistant():
    """Run the smart assistant with all enhanced features."""
    client = Swarm()
    conversation_id = str(uuid.uuid4())[:8]
    messages = []
    agent = smart_assistant

    print(f"\n{'='*50}")
    print("Smart Assistant (Enhanced Swarm)")
    print(f"Conversation ID: {conversation_id}")
    print("Type 'quit' to exit, 'stats' for metrics")
    print(f"{'='*50}\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if user_input.lower() == "stats":
            tool_logger.print_summary()
            continue
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # Execute with rate limiting and retry
        try:
            rate_limiter.acquire()
            response = client.run(
                agent=agent,
                messages=messages,
                debug=False,
            )
        except Exception as e:
            print(f"Error: {e}")
            continue

        # Log tool calls
        for msg in response.messages:
            if msg.get("role") == "tool":
                tool_name = msg.get("tool_name", "unknown")
                log = tool_logger.start_execution(tool_name, {}, agent.name)
                tool_logger.finish_execution(log, result=msg.get("content"))

        # Print response
        for msg in response.messages:
            if msg["role"] == "assistant" and msg.get("content"):
                print(f"{msg.get('sender', 'Assistant')}: {msg['content']}")

        messages.extend(response.messages)
        agent = response.agent

    # Save conversation on exit
    filepath = persistence.save_conversation(
        conversation_id=conversation_id,
        messages=messages,
        agent_name=agent.name,
        context_variables={},
    )
    print(f"\nConversation saved to: {filepath}")
    tool_logger.print_summary()
    log_file = tool_logger.export_logs()
    print(f"Logs exported to: {log_file}")


if __name__ == "__main__":
    run_smart_assistant()
