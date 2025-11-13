from model.state import AgentState
import json

def get_confirmation_node(state: AgentState) -> AgentState:
    """This node accepts HumanMessage as input to confirm the intent"""

    print(json.dumps(state['consequences'], indent=4))
    state['accepted'].append(input("acccept? (Yes/No) "))
    return state

def should_continue(state: AgentState) -> AgentState:
    """ Check if end of entities reached? """
    if state['counter'] >= len(state['entities']):
        return 'end'
    return 'continue'