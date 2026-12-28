from pathlib import Path
import json

def test_rag_deliverables_and_guardrails():
    assert Path("rag/RAPPORT.md").exists()
    gs = json.loads(Path("rag/golden_set.json").read_text(encoding="utf-8"))
    assert len(gs) >= 20
    stats = json.loads(Path("rag/reports/phoenix_stats.json").read_text(encoding="utf-8"))
    assert stats["tokens_in"] > 0
    code = Path("rag/guardrails.py").read_text(encoding="utf-8")
    assert "check_injection" in code and "BLOCKED" in code
