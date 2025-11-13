from model.nodes import *
from model.state import AgentState
from langgraph.graph import StateGraph, START, END

graph = StateGraph(AgentState)

graph.add_node('agent_entry', agent_entry_node)
graph.add_node('speech_processor', stt_processor_node)
graph.add_node('vision_processor', vision_processor_node)
graph.add_node('entity_discovery', entity_discovery_node)
graph.add_node('creator', create_node)
graph.add_node('deletor', delete_node)
graph.add_node('reader', read_node)
graph.add_node('updator', update_node)
graph.add_node('consequence', consequence_generator_node)
graph.add_node('get_confirmation', get_confirmation_node)
graph.add_node('agent_exit', agent_exit_node)
graph.add_node('speech_synthesis', tts_processor_node)


graph.add_edge(START, 'agent_entry')
graph.add_conditional_edges(
    'agent_entry',
    other_input,
    {
        'audio': 'speech_processor',
        'image': 'vision_processor',
        'continue': 'entity_discovery'
    }
)
graph.add_edge('speech_processor', 'entity_discovery')
graph.add_edge('vision_processor', 'entity_discovery')
graph.add_conditional_edges(
    'entity_discovery',
    curd_operation,
    {
        'create': 'creator',
        'delete': 'deletor',
        'update': 'updator',
        'read': 'reader'
    }
)
graph.add_edge('creator', 'consequence')
graph.add_edge('deletor', 'consequence')
graph.add_edge('updator', 'consequence')
graph.add_edge('reader', 'consequence')
graph.add_edge('consequence', 'get_confirmation')
graph.add_conditional_edges(
    'get_confirmation',
    should_continue,
    {
        'continue': 'entity_discovery',
        'end': 'agent_exit',

    }
)
graph.add_conditional_edges(
    'agent_exit',
    read_aloud,
    {
        'read_aloud': 'speech_synthesis',
        'end': END,

    }
)
graph.add_edge('speech_synthesis', END)

movi = graph.compile()