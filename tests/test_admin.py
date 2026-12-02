import json

from fastapi.testclient import TestClient

from api.main import app
from api.routes import admin

client = TestClient(app)


def test_eval_runs(tmp_path, monkeypatch):
    run = {"run": "hybrid", "config": {"retrieval": "hybrid"}, "summary": {"recall@5": 0.9}}
    (tmp_path / "20261202-151952_hybrid.json").write_text(json.dumps(run), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(admin, "RESULTS_DIR", tmp_path)

    runs = client.get("/eval/runs").json()
    assert [r["run"] for r in runs] == ["hybrid"]
    assert runs[0]["created"] == "20261202-151952"
    assert client.get("/eval/runs/20261202-151952_hybrid").json()["summary"]["recall@5"] == 0.9
    assert client.get("/eval/runs/nope").status_code == 404
    assert client.get("/eval/runs/..%2F..%2Fpyproject").status_code == 404
