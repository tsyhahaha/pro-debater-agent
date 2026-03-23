"""
Compatibility entrypoint for local development.

Keeps `uvicorn main:app` and `python main.py` working while the
implementation lives under `debater_agent/`.
"""

from debater_agent.app import TurnAggregator, app

__all__ = ["app", "TurnAggregator"]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "debater_agent.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
