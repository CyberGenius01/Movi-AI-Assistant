from model.nodes.actionCreate import create_node
from model.nodes.actionDelete import delete_node
from model.nodes.actionRead import read_node
from model.nodes.actionUpdate import update_node
from model.nodes.agentEntry import agent_entry_node, other_input
from model.nodes.agentExit import agent_exit_node, read_aloud
from model.nodes.confirmation import get_confirmation_node, should_continue
from model.nodes.consequenceGenerator import consequence_generator_node
from model.nodes.entityDiscovery import entity_discovery_node, curd_operation
from model.nodes.sttProcessor import stt_processor_node
from model.nodes.visionProcessor import vision_processor_node
from model.nodes.ttsProcessor import tts_processor_node