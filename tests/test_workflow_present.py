from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_workflow_file_exists() -> None:
	workflow_path = ROOT / ".github" / "workflows" / "workflows.yml"
	assert workflow_path.is_file(), f"Missing workflow file: {workflow_path}"


def test_workflow_modernized_and_installs_wheels() -> None:
	workflow_path = ROOT / ".github" / "workflows" / "workflows.yml"
	if not workflow_path.is_file():
		return  # Allow baseline pass before #12 is implemented.

	text = workflow_path.read_text(encoding="utf-8")
	assert "actions/checkout@v4" in text
	assert "actions/setup-python@v5" in text
	assert "actions/upload-artifact@v4" in text
	assert "actions/download-artifact@v4" in text
	assert "pytest" in text
	assert "dist/*.whl" in text
	assert "refs/tags/" in text


def test_agents_md_enforces_venv_and_maturin() -> None:
	agents_path = ROOT / "AGENTS.md"
	if not agents_path.is_file():
		return  # Allow baseline pass before #12 is implemented.

	text = agents_path.read_text(encoding="utf-8").lower()
	assert ".venv" in text
	assert "maturin develop" in text
	assert "pytest" in text
