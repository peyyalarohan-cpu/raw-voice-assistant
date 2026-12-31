"""Unit tests — Planner data model (Plan / Step)."""
from __future__ import annotations

from raw.agents.supervisor.models import Plan, Step


class TestStep:
    def test_construct_with_description_only(self) -> None:
        step = Step(description="Search Google for the query")
        assert step.description == "Search Google for the query"
        assert step.tool is None
        assert step.completed is False
        assert step.observation is None

    def test_mark_completed_with_observation(self) -> None:
        step = Step(description="Read the top result")
        step.completed = True
        step.observation = "Found 10 candidate destinations."
        assert step.completed is True
        assert step.observation == "Found 10 candidate destinations."


class TestPlan:
    def test_construct_defaults(self) -> None:
        plan = Plan(intent="Research top destinations in Japan")
        assert plan.intent == "Research top destinations in Japan"
        assert plan.steps == []
        assert plan.needs_clarification is False
        assert plan.clarification_question is None
        assert plan.requires_browser is False
        assert plan.requires_network is False

    def test_steps_default_is_not_shared_between_instances(self) -> None:
        # Guards against the classic mutable-default-argument bug.
        plan_a = Plan(intent="a")
        plan_b = Plan(intent="b")
        plan_a.steps.append(Step(description="only in a"))
        assert plan_b.steps == []

    def test_construct_with_steps_and_flags(self) -> None:
        steps = [Step(description="navigate"), Step(description="search")]
        plan = Plan(
            intent="Research Japan travel",
            steps=steps,
            requires_browser=True,
            requires_network=True,
        )
        assert plan.steps == steps
        assert plan.requires_browser is True
        assert plan.requires_network is True

    def test_needs_clarification_with_question(self) -> None:
        plan = Plan(
            intent="Change my wallpaper",
            needs_clarification=True,
            clarification_question="Which category — nature, anime, or cyberpunk?",
        )
        assert plan.needs_clarification is True
        assert plan.clarification_question == "Which category — nature, anime, or cyberpunk?"
