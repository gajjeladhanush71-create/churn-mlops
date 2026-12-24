"""Snowflake Streamlit app: renders its setup guidance without a session.

The app gets its Snowpark session from Streamlit-in-Snowflake or from
SNOWFLAKE_* env vars; with neither available it must explain the setup
instead of crashing. Live Snowflake behaviour is covered by verify.sql.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "deploy" / "snowflake" / "streamlit_app.py"
SNOWFLAKE_ENV = (
    "SNOWFLAKE_ACCOUNT",
    "SNOWFLAKE_USER",
    "SNOWFLAKE_PASSWORD",
    "SNOWFLAKE_WAREHOUSE",
    "SNOWFLAKE_DATABASE",
    "SNOWFLAKE_ROLE",
)


def test_snowflake_app_shows_setup_guidance_without_connection(monkeypatch):
    for name in SNOWFLAKE_ENV:
        monkeypatch.delenv(name, raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception, [element.value for element in app.exception]
    text = "\n".join(str(element.value) for element in app.markdown)
    warnings = "\n".join(str(element.value) for element in app.warning)
    assert "Snowflake connection not configured" in warnings
    assert "streamlit run deploy/snowflake/streamlit_app.py" in text
