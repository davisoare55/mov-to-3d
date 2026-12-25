"""The agent skill must only name tools and commands that exist."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = (ROOT / "skills/mov-to-3d/SKILL.md").read_text()


def test_skill_header():
    head = SKILL.split("---")[1]
    assert "name: mov-to-3d\n" in head
    assert 0 < len(re.search(r"description: (.+)", head)[1]) <= 1024


def test_skill_names_real_tools_and_commands():
    table = SKILL.split("## Steps")[1].split("## Choose")[0]
    tools = set(re.findall(r"`([a-z]+_[a-z]+)`", table))
    commands = set(re.findall(r"`mov-to-3d ([a-z]+)", table))
    server = (ROOT / "src/mov_to_3d/mcp_server.py").read_text()
    cli = (ROOT / "src/mov_to_3d/cli.py").read_text()
    assert len(tools) == 8 and all(f"def {t}(" in server for t in tools)
    assert len(commands) == 6 and all(f'"{c}"' in cli for c in commands)
