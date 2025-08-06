import asyncio
import sys
import os
from dotenv import load_dotenv
from contextlib import AsyncExitStack

from mcp_client import MCPClient
from core.gemini import Gemini
from core.claude import Claude

from core.cli_chat import CliChat
from core.cli import CliApp

load_dotenv()

# AI Service Configuration
ai_service = os.getenv("AI_SERVICE", "gemini").lower()

# Gemini Config
gemini_model = os.getenv("GEMINI_MODEL", "")
google_api_key = os.getenv("GOOGLE_API_KEY", "")

# Claude Config  
claude_model = os.getenv("CLAUDE_MODEL", "")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "")

# Validate configuration based on selected service
if ai_service == "gemini":
    assert gemini_model, "Error: GEMINI_MODEL cannot be empty when using Gemini. Update .env"
    assert google_api_key, "Error: GOOGLE_API_KEY cannot be empty when using Gemini. Update .env"
elif ai_service == "claude":
    assert claude_model, "Error: CLAUDE_MODEL cannot be empty when using Claude. Update .env"
    assert anthropic_api_key, "Error: ANTHROPIC_API_KEY cannot be empty when using Claude. Update .env"
else:
    raise ValueError(f"Invalid AI_SERVICE: {ai_service}. Must be 'gemini' or 'claude'")


async def main():
    # Initialize the appropriate AI service
    if ai_service == "gemini":
        ai_service_instance = Gemini(model=gemini_model)
    else:  # claude
        ai_service_instance = Claude(model=claude_model)

    server_scripts = sys.argv[1:]
    clients = {}

    command, args = (
        ("uv", ["run", "mcp_server.py"])
        if os.getenv("USE_UV", "0") == "1"
        else ("python", ["mcp_server.py"])
    )

    async with AsyncExitStack() as stack:
        doc_client = await stack.enter_async_context(
            MCPClient(command=command, args=args)
        )
        clients["doc_client"] = doc_client

        for i, server_script in enumerate(server_scripts):
            client_id = f"client_{i}_{server_script}"
            client = await stack.enter_async_context(
                MCPClient(command="uv", args=["run", server_script])
            )
            clients[client_id] = client

        chat = CliChat(
            doc_client=doc_client,
            clients=clients,
            ai_service=ai_service_instance,
        )

        cli = CliApp(chat)
        await cli.initialize()
        await cli.run()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
