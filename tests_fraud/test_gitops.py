from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent


def test_gitops_schema_matches_the_real_one():
    docs = yaml.safe_load_all((ROOT / "deploy/gitops/deps/deps.yaml").read_text())
    schema = next(d for d in docs if d["kind"] == "ConfigMap")["data"]["init.sql"]
    assert schema.strip() == (ROOT / "src/ml_platform/fraud/db/init.sql").read_text().strip()
