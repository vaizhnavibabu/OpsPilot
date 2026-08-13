from src.agent.state import CaseState


def create_draft(state: CaseState) -> CaseState:

    source_names = [
        document["source"]
        for document in state.retrieved_documents
    ]

    sources = ", ".join(source_names)

    if state.intent == "refund":
        state.draft = (
            "The customer is requesting a refund. "
            "The request should be reviewed by the "
            "appropriate human team before any refund "
            "decision is made. "
            f"Relevant policy: {sources}"
        )

    elif state.intent == "access":
        state.draft = (
            "The customer appears to have an account "
            "access problem. Provide the standard password "
            "recovery process and avoid requesting sensitive "
            "authentication information. "
            f"Relevant policy: {sources}"
        )

    elif state.intent == "outage":
        state.draft = (
            "The customer has reported a possible production "
            "outage. The incident should be checked by the "
            "appropriate operations team. Do not claim that "
            "the incident is resolved without confirmation. "
            f"Relevant policy: {sources}"
        )

    else:
        state.draft = (
            "The ticket should be reviewed using the retrieved "
            f"support policy. Relevant policy: {sources}"
        )

    return state