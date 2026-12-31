"""
RAW Conversation State Machine — states and transitions.
"""
from __future__ import annotations

from enum import Enum


class ConversationState(str, Enum):
    IDLE = "IDLE"
    WAKE_DETECTED = "WAKE_DETECTED"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    UNDERSTANDING = "UNDERSTANDING"
    # Agentic Core: the Planner turns the command into a Plan{steps[]} before
    # any tool call is made. Separate from EXECUTING so the UI/audit trail can
    # distinguish "deciding what to do" from "doing it".
    PLANNING = "PLANNING"
    SPEAKING = "SPEAKING"
    WAITING_FOR_RESPONSE = "WAITING_FOR_RESPONSE"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


# Valid transitions: from_state → set of allowed to_states
VALID_TRANSITIONS: dict[ConversationState, set[ConversationState]] = {
    ConversationState.IDLE: {ConversationState.WAKE_DETECTED},
    ConversationState.WAKE_DETECTED: {
        ConversationState.SPEAKING,  # greet "How can I help?" right after waking
        ConversationState.LISTENING,
        ConversationState.IDLE,
    },
    ConversationState.LISTENING: {
        ConversationState.TRANSCRIBING,
        ConversationState.IDLE,
        ConversationState.ERROR,
    },
    ConversationState.TRANSCRIBING: {
        ConversationState.UNDERSTANDING,
        ConversationState.LISTENING,  # re-listen on low confidence
        ConversationState.SPEAKING,   # speak the "did you mean…?" re-prompt
        ConversationState.ERROR,
    },
    ConversationState.UNDERSTANDING: {
        ConversationState.SPEAKING,
        ConversationState.PLANNING,
        ConversationState.EXECUTING,
        ConversationState.WAITING_FOR_RESPONSE,
        ConversationState.ERROR,
    },
    ConversationState.PLANNING: {
        ConversationState.EXECUTING,
        ConversationState.WAITING_FOR_RESPONSE,  # planner needs a clarifying answer
        ConversationState.SPEAKING,               # e.g. speak the plan before acting
        ConversationState.ERROR,
    },
    ConversationState.SPEAKING: {
        ConversationState.WAITING_FOR_RESPONSE,
        ConversationState.LISTENING,   # after greeting, listen for the command
        ConversationState.IDLE,
        ConversationState.COMPLETED,
        ConversationState.EXECUTING,
        # A command-level approval grant speaks "Approved, proceeding." then
        # re-enters _plan_and_execute, which starts at PLANNING.
        ConversationState.PLANNING,
        ConversationState.ERROR,       # execution error path speaks then errors
    },
    ConversationState.WAITING_FOR_RESPONSE: {
        ConversationState.LISTENING,
        ConversationState.TRANSCRIBING,  # user's spoken reply arrives directly
        ConversationState.EXECUTING,  # mid-loop tool-call approval resolved; AgentLoop resumes
        ConversationState.IDLE,  # timeout
        ConversationState.ERROR,
    },
    ConversationState.EXECUTING: {
        ConversationState.EXECUTING,  # next observe->think->act iteration (AgentLoop)
        ConversationState.SPEAKING,
        ConversationState.WAITING_FOR_RESPONSE,
        ConversationState.COMPLETED,
        ConversationState.ERROR,
    },
    ConversationState.COMPLETED: {ConversationState.IDLE},
    ConversationState.ERROR: {ConversationState.IDLE},
}


class InvalidTransitionError(Exception):
    pass


class StateMachine:
    def __init__(self, initial: ConversationState = ConversationState.IDLE) -> None:
        self._state = initial
        self._listeners: list = []

    @property
    def state(self) -> ConversationState:
        return self._state

    def transition(self, new_state: ConversationState) -> None:
        allowed = VALID_TRANSITIONS.get(self._state, set())
        if new_state not in allowed:
            raise InvalidTransitionError(
                f"Cannot transition {self._state} → {new_state}. "
                f"Allowed: {', '.join(s.value for s in allowed)}"
            )
        old_state = self._state
        self._state = new_state
        for listener in self._listeners:
            listener(old_state, new_state)

    def on_transition(self, callback: object) -> None:
        self._listeners.append(callback)

    def can_transition(self, new_state: ConversationState) -> bool:
        return new_state in VALID_TRANSITIONS.get(self._state, set())

    def reset(self) -> None:
        self._state = ConversationState.IDLE
