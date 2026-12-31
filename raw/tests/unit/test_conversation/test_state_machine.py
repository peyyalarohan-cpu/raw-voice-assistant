"""Unit tests — Conversation State Machine."""
import pytest

from raw.conversation.state_machine.states import (
    ConversationState,
    InvalidTransitionError,
    StateMachine,
)


@pytest.fixture
def sm() -> StateMachine:
    return StateMachine()


class TestStateMachine:
    def test_initial_state_is_idle(self, sm):
        assert sm.state == ConversationState.IDLE

    def test_idle_to_wake_detected(self, sm):
        sm.transition(ConversationState.WAKE_DETECTED)
        assert sm.state == ConversationState.WAKE_DETECTED

    def test_wake_to_listening(self, sm):
        sm.transition(ConversationState.WAKE_DETECTED)
        sm.transition(ConversationState.LISTENING)
        assert sm.state == ConversationState.LISTENING

    def test_listening_to_transcribing(self, sm):
        sm.transition(ConversationState.WAKE_DETECTED)
        sm.transition(ConversationState.LISTENING)
        sm.transition(ConversationState.TRANSCRIBING)
        assert sm.state == ConversationState.TRANSCRIBING

    def test_invalid_transition_raises(self, sm):
        with pytest.raises(InvalidTransitionError):
            sm.transition(ConversationState.EXECUTING)  # Can't jump from IDLE

    def test_full_happy_path(self, sm):
        path = [
            ConversationState.WAKE_DETECTED,
            ConversationState.LISTENING,
            ConversationState.TRANSCRIBING,
            ConversationState.UNDERSTANDING,
            ConversationState.EXECUTING,
            ConversationState.SPEAKING,
            ConversationState.COMPLETED,
            ConversationState.IDLE,
        ]
        for state in path:
            sm.transition(state)
        assert sm.state == ConversationState.IDLE

    def test_error_can_reset_to_idle(self, sm):
        sm.transition(ConversationState.WAKE_DETECTED)
        sm.transition(ConversationState.LISTENING)
        sm.transition(ConversationState.ERROR)
        sm.transition(ConversationState.IDLE)
        assert sm.state == ConversationState.IDLE

    def test_can_transition_check(self, sm):
        assert sm.can_transition(ConversationState.WAKE_DETECTED)
        assert not sm.can_transition(ConversationState.EXECUTING)

    def test_reset_returns_to_idle(self, sm):
        sm.transition(ConversationState.WAKE_DETECTED)
        sm.reset()
        assert sm.state == ConversationState.IDLE

    def test_listener_called_on_transition(self, sm):
        transitions = []
        sm.on_transition(lambda old, new: transitions.append((old, new)))
        sm.transition(ConversationState.WAKE_DETECTED)
        assert len(transitions) == 1
        assert transitions[0] == (ConversationState.IDLE, ConversationState.WAKE_DETECTED)


class TestAgenticCoreStateTransitions:
    """Agentic Core: a PLANNING step between UNDERSTANDING and EXECUTING, plus an
    EXECUTING self-loop so the observe->think->act loop can iterate steps
    without illegally "restarting" the state machine on every tool call."""

    def test_planning_state_exists(self):
        assert ConversationState.PLANNING.value == "PLANNING"

    def test_understanding_to_planning(self, sm):
        sm.transition(ConversationState.WAKE_DETECTED)
        sm.transition(ConversationState.LISTENING)
        sm.transition(ConversationState.TRANSCRIBING)
        sm.transition(ConversationState.UNDERSTANDING)
        sm.transition(ConversationState.PLANNING)
        assert sm.state == ConversationState.PLANNING

    def test_planning_to_executing(self, sm):
        for state in [
            ConversationState.WAKE_DETECTED,
            ConversationState.LISTENING,
            ConversationState.TRANSCRIBING,
            ConversationState.UNDERSTANDING,
            ConversationState.PLANNING,
            ConversationState.EXECUTING,
        ]:
            sm.transition(state)
        assert sm.state == ConversationState.EXECUTING

    def test_planning_to_waiting_for_response(self, sm):
        # The planner asked a clarifying question before executing.
        for state in [
            ConversationState.WAKE_DETECTED,
            ConversationState.LISTENING,
            ConversationState.TRANSCRIBING,
            ConversationState.UNDERSTANDING,
            ConversationState.PLANNING,
            ConversationState.WAITING_FOR_RESPONSE,
        ]:
            sm.transition(state)
        assert sm.state == ConversationState.WAITING_FOR_RESPONSE

    def test_planning_to_error(self, sm):
        for state in [
            ConversationState.WAKE_DETECTED,
            ConversationState.LISTENING,
            ConversationState.TRANSCRIBING,
            ConversationState.UNDERSTANDING,
            ConversationState.PLANNING,
            ConversationState.ERROR,
        ]:
            sm.transition(state)
        assert sm.state == ConversationState.ERROR

    def test_speaking_to_planning(self, sm):
        # A command-level approval grant speaks "Approved, proceeding." (->
        # SPEAKING) then re-enters _plan_and_execute, which starts at PLANNING.
        for state in [
            ConversationState.WAKE_DETECTED,
            ConversationState.LISTENING,
            ConversationState.TRANSCRIBING,
            ConversationState.UNDERSTANDING,
            ConversationState.SPEAKING,
            ConversationState.PLANNING,
        ]:
            sm.transition(state)
        assert sm.state == ConversationState.PLANNING

    def test_waiting_for_response_back_to_executing(self, sm):
        # A mid-loop tool-call approval pauses EXECUTING at WAITING_FOR_RESPONSE
        # (see AgentLoop) and must be able to resume EXECUTING once resolved.
        for state in [
            ConversationState.WAKE_DETECTED,
            ConversationState.LISTENING,
            ConversationState.TRANSCRIBING,
            ConversationState.UNDERSTANDING,
            ConversationState.EXECUTING,
            ConversationState.WAITING_FOR_RESPONSE,
            ConversationState.EXECUTING,
        ]:
            sm.transition(state)
        assert sm.state == ConversationState.EXECUTING

    def test_executing_self_loop_for_iterated_steps(self, sm):
        for state in [
            ConversationState.WAKE_DETECTED,
            ConversationState.LISTENING,
            ConversationState.TRANSCRIBING,
            ConversationState.UNDERSTANDING,
            ConversationState.EXECUTING,
            ConversationState.EXECUTING,  # next observe->think->act iteration
            ConversationState.EXECUTING,
        ]:
            sm.transition(state)
        assert sm.state == ConversationState.EXECUTING
