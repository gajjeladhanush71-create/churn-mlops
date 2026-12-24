from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "src" / "churn_mlops" / "dashboard.py"
PAGES = ["Overview", "Score a customer", "Monitoring", "Registry", "Test cases", "Data & reset"]


def _start_app(monkeypatch, config_path: Path) -> AppTest:
    monkeypatch.setenv("CHURN_MLOPS_CONFIG", str(config_path))
    app = AppTest.from_file(str(DASHBOARD), default_timeout=120)
    app.run()
    return app


def _markdown_text(app: AppTest) -> str:
    return "\n".join(str(element.value) for element in app.markdown)


def test_dashboard_renders_every_page_and_scores_a_customer(trained_copy, monkeypatch):
    app = _start_app(monkeypatch, trained_copy["config_path"])
    assert not app.exception

    nav = app.sidebar.radio(key="nav")
    assert nav.value == "Overview"
    assert len(nav.options) == len(PAGES)
    for page in PAGES:
        app.sidebar.radio(key="nav").set_value(page).run()
        assert not app.exception, [element.value for element in app.exception]

    app.sidebar.radio(key="nav").set_value("Score a customer").run()
    app.button(key="preset_high").click().run()
    assert app.session_state["f_age"] == 29
    submit = next(button for button in app.button if button.label == "Predict churn risk")
    submit.click().run()
    assert not app.exception, [element.value for element in app.exception]

    prediction = app.session_state["last_prediction"]
    assert prediction["model_version"] == "v1"
    assert prediction["churn_prediction"] in (0, 1)
    assert prediction["risk_band"] in ("low", "medium", "high")
    assert 0.0 <= prediction["churn_probability"] <= 1.0
    details = _markdown_text(app) + "\n".join(str(element.value) for element in app.caption)
    assert "Churn probability" in details
    assert "this prediction was added to the monitoring log" in details

    log_path = trained_copy["root"] / "monitoring" / "predictions.jsonl"
    assert log_path.is_file()
    assert "dashboard" in log_path.read_text(encoding="utf-8")


def test_dashboard_test_cases_page_renders(trained_copy, monkeypatch):
    app = _start_app(monkeypatch, trained_copy["config_path"])
    app.sidebar.radio(key="nav").set_value("Test cases").run()
    assert not app.exception, [element.value for element in app.exception]
    details = _markdown_text(app)
    assert "Case 01" in details
    assert "Holdout test" in details
    assert "R² benchmark" in details


def test_dashboard_reset_full_clears_state_and_shows_empty_overview(trained_copy, monkeypatch):
    root = trained_copy["root"]
    app = _start_app(monkeypatch, trained_copy["config_path"])
    app.sidebar.radio(key="nav").set_value("Data & reset").run()
    assert not app.exception

    reset_button = app.button(key="reset_button")
    assert reset_button.disabled is True
    app.checkbox(key="reset_confirm").set_value(True).run()
    assert app.button(key="reset_button").disabled is False

    app.button(key="reset_button").click().run()
    assert not app.exception, [element.value for element in app.exception]
    assert any("Workspace reset" in message.value for message in app.success)
    for name in ("data", "models", "mlruns", "monitoring", "artifacts"):
        assert not (root / name).exists(), f"{name} should have been removed"
    assert (root / "config" / "config.yaml").is_file()

    app.sidebar.radio(key="nav").set_value("Overview").run()
    assert not app.exception
    assert "No production model yet" in _markdown_text(app)
    assert any(button.label == "Run the pipeline now" for button in app.button)


def test_dashboard_data_scope_reset_keeps_registered_models(trained_copy, monkeypatch):
    root = trained_copy["root"]
    app = _start_app(monkeypatch, trained_copy["config_path"])
    app.sidebar.radio(key="nav").set_value("Data & reset").run()
    app.radio(key="reset_scope").set_value("data").run()
    app.checkbox(key="reset_confirm").set_value(True).run()
    app.button(key="reset_button").click().run()
    assert not app.exception, [element.value for element in app.exception]

    assert not (root / "data").exists()
    assert (root / "models" / "registry.json").is_file()
    assert (root / "mlruns").is_dir()
    assert (root / "artifacts").is_dir()
    assert any("Workspace reset" in message.value for message in app.success)
