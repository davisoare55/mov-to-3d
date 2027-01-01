"""Testar a previsão usada pelo salvamento automático sem escrever em projetos do Davi."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_autosave_counts_mesh_and_all_linked_media():
    swift = shutil.which("swift")
    if not swift:
        pytest.skip("Needs Swift")
    source = (Path(__file__).parents[1]/"app"/"Studio.swift").read_text()
    start = source.index("private enum ProjectSpace {")
    body = source[start:source.index("private let projectType =",start)]
    assert "ProjectSpace.accepts(" in source[source.index("func scheduleRecovery()"):]
    assert '49_800_000_000' not in source
    code = "import Foundation\n" + body + """
func check(_ bytes:Int?,_ list:[Int],_ backup:Int=1)->Bool {
   ProjectSpace.accepts(free:bytes, lengths:list, document:backup)
}
precondition(check(1_500_000_000,[40_000_000, 96_000_000]))
precondition(!check(1_500_000_000,[40_000_000, 96_000_000, 1_300_000_000]))
precondition(!check(256_000_000,[]))
precondition(!check(700_000_000,[400_000_000],80_000_000))
precondition(check(850_000_000,[400_000_000],80_000_000))
precondition(!check(nil,[]))
precondition(!check(1_000_000_000,[0]))
precondition(!check(Int.max,[Int.max,4]))
precondition(!check(Int.max,[50],Int.max))
precondition(!check(-1,[1]))
precondition(!check(Int.max,[-1]))
print("ok")
"""
    p=subprocess.run([swift,"-"],input=code,capture_output=True,text=True,timeout=60)
    assert p.returncode==0 and p.stdout.strip()=="ok",p.stderr
