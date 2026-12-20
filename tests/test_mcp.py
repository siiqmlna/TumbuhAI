"""Uji MCP server end-to-end tanpa LLM dan tanpa API key.

Jalankan:  python tests/test_mcp.py
"""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = str(Path(__file__).resolve().parent.parent / "src" / "mcp_server.py")


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print("Tool tersedia:", [t.name for t in tools])
            for plant in ["Cabai", "Basil", "Mangga"]:
                out = await session.call_tool("get_sensor_status", {"plant": plant})
                print(f"\n--- get_sensor_status('{plant}') ---")
                print(out.content[0].text)
            out = await session.call_tool("get_watering_schedule", {"plant": "Monstera"})
            print("\n--- get_watering_schedule('Monstera') ---")
            print(out.content[0].text)


asyncio.run(main())
