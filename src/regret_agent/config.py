"""Limits for one experiment. All are CLI options."""

from __future__ import annotations

from pydantic import BaseModel


class Budget(BaseModel):
    # interview
    interview_rounds: int = 3
    # research
    max_tasks: int = 6
    research_steps: int = 6
    agent_turns: int = 30  # per question, Agent SDK researchers only
    research_rounds: int = 2
    workers: int = 6
    # tokens
    tokens: int = 2_000_000
    research_token_share: float = 0.6  # 70% of it goes to the first round, the rest to follow-up questions
    review_token_share: float = 0.15  # kept back so that a revised model can still be reviewed
    # modelling
    model_rounds: int = 3
    model_repairs: int = 3
    # execution
    simulations: int = 20_000
    sweep: int = 4_000  # lives per point when one parameter is moved at a time
    outer: int = 2_000  # people behind each 90% range
    inner: int = 100  # lives of each; fewer would distort the range
    simulation_seconds: int = 300
    seed: int = 20240501
    unsafe: bool = False
    # verdict thresholds, on the width of the 90% range of the probability
    max_world_width: float = 0.6
    close_call: float = 0.05  # this near to max_world_width, either side, the report calls the verdict a toss-up
    personal_effect: float = 0.2
    ask_effect: float = 0.1  # ask the person only what moves the probability by at least this much
