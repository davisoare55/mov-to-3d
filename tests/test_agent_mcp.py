"""Real MCP conversation over stdio, with the stand-in engine."""
import asyncio
import json
import os
import sys
import time

from mcp import StdioServerParameters
from mcp.client import Client


def test_agent_conversation(clips, fake_engine, tmp_path):
    env = {k: os.environ[k] for k in ("PATH", "HOME", "MOV_TO_3D_PYTHON", "PYTHONPATH") if k in os.environ}
    server = StdioServerParameters(command=sys.executable, env=env, args=[
        "-m", "mov_to_3d", "mcp", "--allow", str(clips), "--output", str(tmp_path / "out")])

    async def talk():
        async with Client(server) as c:
            async def call(name, /, **args):
                r = await c.call_tool(name, args)
                return r.is_error, r.content[0].text if r.is_error else json.loads(r.content[0].text)

            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert len(tools) == 11 and "export_compositor" in tools and all(t.description and t.annotations for t in tools.values())
            assert {n for n, t in tools.items() if t.annotations.read_only_hint} == {
                "check_setup", "inspect_video", "get_job", "list_jobs", "get_summary", "read_track"}
            clip = str(clips / "clip.mp4")
            assert (await call("inspect_video", video=clip))[1]["frames"] == 3
            error, text = await call("inspect_video", video="/etc/passwd")
            assert error and "allowed folders" in text
            assert (await call("start_tracking", video=clip, areas=["camera", "--x"]))[0]
            assert (await call("start_tracking", video=clip, names=["--saida"]))[0]
            _, job = await call("start_tracking", video=clip)
            for _ in range(100):
                _, row = await call("get_job", job_id=job["job_id"])
                if row["state"] == "done":
                    break
                await asyncio.sleep(.05)
            assert row["state"] == "done"
            _, summary = await call("get_summary", job_id=job["job_id"])
            assert summary["areas"]["Camera"]["measured"] == 2
            error, text = await call("read_track", job_id=job["job_id"], name="Nope")
            assert error and "Camera" in text
            _, path = await call("read_track", job_id=job["job_id"], name="Camera", count=2)
            assert [r["state"] for r in path["frames"]] == ["medida", "estimada"] and path["frames"][0]["focal_px"] == 60
            _, slow = await call("start_tracking", video=clip, names=["slow"])
            pid = tmp_path / "out" / slow["job_id"] / "pid"
            while not pid.exists() or not pid.read_text():
                await asyncio.sleep(.02)
            return int(pid.read_text())

    engine = asyncio.run(asyncio.wait_for(talk(), 60))
    # Closing the conversation stops the running engine.
    for _ in range(100):
        try:
            os.kill(engine, 0)
        except ProcessLookupError:
            return
        time.sleep(.05)
    raise AssertionError("the engine outlived the conversation")
