"""
Multi-language support agent example.
Demonstrates agent handoff with language detection and translation.
"""
from swarm import Swarm, Agent

# Language-specific agents
chinese_agent = Agent(
    name="中文助手",
    instructions="""你是一个中文助手。你只能用中文回答问题。
如果用户使用其他语言，请先将问题翻译成中文，然后用中文回答。
保持友好、专业的语气。""",
)

english_agent = Agent(
    name="English Assistant",
    instructions="""You are an English assistant. You can only respond in English.
If the user speaks another language, translate the question to English first, then answer in English.
Be friendly and professional.""",
)

japanese_agent = Agent(
    name="日本語アシスタント",
    instructions="""あなたは日本語のアシスタントです。日本語でのみ回答できます。
ユーザーが他の言語を使用している場合、まず質問を日本語に翻訳してから、日本語で回答してください。
親切でプロフェッショナルな態度を保ってください。""",
)


def transfer_to_chinese():
    """Transfer to Chinese assistant when user speaks Chinese."""
    return chinese_agent


def transfer_to_english():
    """Transfer to English assistant when user speaks English."""
    return english_agent


def transfer_to_japanese():
    """Transfer to Japanese assistant when user speaks Japanese."""
    return japanese_agent


# Main router agent
router_agent = Agent(
    name="Language Router",
    instructions="""You are a language detection router. Detect the language of the user's message
and transfer them to the appropriate language assistant.

Supported languages:
- Chinese (中文) -> transfer to Chinese assistant
- English -> transfer to English assistant
- Japanese (日本語) -> transfer to Japanese assistant

If the language is unclear, default to English assistant.
Always transfer - do not try to answer directly.""",
    functions=[transfer_to_chinese, transfer_to_english, transfer_to_japanese],
)


def run_multi_language_demo():
    """Run the multi-language agent demo."""
    client = Swarm()

    test_messages = [
        "你好，我想了解人工智能的最新发展。",
        "What is machine learning?",
        "機械学習について教えてください。",
        "How does natural language processing work?",
        "请解释一下深度学习的原理。",
    ]

    for msg in test_messages:
        print(f"\n{'='*50}")
        print(f"User: {msg}")
        print(f"{'='*50}")

        response = client.run(
            agent=router_agent,
            messages=[{"role": "user", "content": msg}],
        )
        print(f"{response.agent.name}: {response.messages[-1]['content']}")


if __name__ == "__main__":
    run_multi_language_demo()
