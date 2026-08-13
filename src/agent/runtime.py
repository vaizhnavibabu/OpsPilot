from src.agent.critic import run_critic
from src.agent.drafter import create_draft
from src.agent.hitl import apply_hitl_policy
from src.agent.planner import run_planner
from src.agent.state import CaseState


def run_ops_pilot(
    ticket_id: str,
    ticket_text: str,
) -> CaseState:

    state = CaseState(
        ticket_id=ticket_id,
        ticket_text=ticket_text,
    )

    state.trace.append(
        {
            "step": "ticket_received",
            "status": "completed",
        }
    )

    state = run_planner(state)

    state.trace.append(
        {
            "step": "planning_and_tools",
            "intent": state.intent,
            "escalation": state.escalation,
        }
    )

    state = create_draft(state)

    state.trace.append(
        {
            "step": "draft_created",
            "status": "completed",
        }
    )

    state = run_critic(state)

    state.trace.append(
        {
            "step": "critic",
            "status": state.critic_status,
        }
    )

    state = apply_hitl_policy(state)

    state.trace.append(
        {
            "step": "routing",
            "route": state.final_route,
        }
    )

    return state