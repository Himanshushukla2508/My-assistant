"""Module 4: The chat agent.

services -> one object that holds the LLM and the three module services
router   -> decides which module a message belongs to (documents/tasks/email/general)
tools    -> the actions the model may ask for, with argument checks and risk levels
memory   -> conversations, messages, per-conversation state, tool-call log
agent    -> the loop: route -> ask the model -> check -> confirm if risky -> run -> reply
"""
