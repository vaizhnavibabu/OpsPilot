from src.agent.state import CaseState
from src.agent.tools import (
    classify_escalation,
    classify_intent,
    retrieve_policy,
)


def run_planner(state: CaseState) -> CaseState:

    escalation_result = classify_escalation(
        state.ticket_text
    )

    state.escalation = escalation_result["escalation"]
    state.escalation_probability = (
        escalation_result["probability"]
    )

    intent_result = classify_intent(
        state.ticket_text
    )

    state.intent = intent_result["intent"]
    state.intent_confidence = intent_result["confidence"]

    state.retrieved_documents = retrieve_policy(
        state.ticket_text
    )

    return state