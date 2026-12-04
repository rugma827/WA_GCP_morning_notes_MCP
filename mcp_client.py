import json
import os
import asyncio
from typing import Dict, Optional
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.sse import sse_client

load_dotenv(Path(__file__).parent / ".env", override=True)

_CONNECT_TIMEOUT = 30.0  # seconds — Cloud Run cold start can be slow


class MCPManager:
    def __init__(self, config_path: str = "mcp_config.json"):
        self.config_path = config_path
        self.servers: Dict[str, dict] = {}
        self.sessions: Dict[str, ClientSession] = {}
        self.exit_stacks: Dict[str, AsyncExitStack] = {}
        self.load_config()

    def load_config(self):
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_servers = data.get("servers", {})
            # Resolve env var placeholders in URLs
            self.servers = {}
            for name, cfg in raw_servers.items():
                resolved = dict(cfg)
                url = resolved.get("url", "")
                if url.startswith("${") and url.endswith("}"):
                    env_key = url[2:-1]
                    resolved["url"] = os.getenv(env_key, url)
                self.servers[name] = resolved
        except Exception as e:
            print(f"Could not load MCP config: {e}")

    async def get_client(self, server_name: str) -> Optional[ClientSession]:
        if server_name in self.sessions:
            return self.sessions[server_name]

        cfg = self.servers.get(server_name)
        if not cfg:
            print(f"Server '{server_name}' not found in config.")
            return None

        url = cfg.get("url")
        if not url:
            print(f"Server '{server_name}' has no URL.")
            return None

        stack = AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(
                sse_client(url, timeout=_CONNECT_TIMEOUT)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self.sessions[server_name] = session
            self.exit_stacks[server_name] = stack
            print(f"Connected to MCP server: {server_name} ({url})")
            return session
        except Exception as e:
            cause = e.exceptions[0] if isinstance(e, ExceptionGroup) else e
            print(f"Failed to connect to MCP server '{server_name}': {cause}")
            await stack.aclose()
            return None

    async def cleanup(self):
        for name, stack in self.exit_stacks.items():
            print(f"Closing MCP connection to {name}...")
            await stack.aclose()
        self.sessions.clear()
        self.exit_stacks.clear()


mcp_manager = MCPManager()
