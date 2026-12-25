"""Limits for one experiment. All are CLI options."""

from __future__ import annotations

from pydantic import BaseModel


class Budget(BaseModel):
    # research
    max_tasks: int = 6
    research_steps: int = 6
    agent_turns: int = 30  # per question, Agent SDK researchers only
    research_rounds: int = 2
    workers: int = 6
    # tokens
    tokens: int = 1_500_000
    research_token_share: float = 0.6
    # modelling
    model_rounds: int = 3
    model_repairs: int = 3
    # execution
    simulations: int = 20_000
    outer: int = 200
    inner: int = 500
    simulation_seconds: int = 180
    seed: int = 20240501
    unsafe: bool = False
    # verdict thresholds, on the width of the 90% range of the probability
    max_world_width: float = 0.6
    personal_effect: float = 0.2
