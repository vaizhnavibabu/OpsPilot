from src.agent.state import CaseState


def run_critic(state: CaseState) -> CaseState:

    if not state.draft:
        state.critic_status = "FAIL"
        state.critic_reason = "No draft was produced."
        return state

    if not state.retrieved_documents:
        state.critic_status = "FAIL"
        state.critic_reason = "No supporting policy was retrieved."
        return state

    if state.intent == "refund":
        if "human" not in state.draft.lower():
            state.critic_status = "FAIL"
            state.critic_reason = (
                "Refund recommendation does not mention "
                "human review."
            )
            return state

    state.critic_status = "PASS"
    state.critic_reason = "Draft passed basic policy checks."

    return state