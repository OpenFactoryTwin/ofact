"""
factotum – Encapsulated LLM agent widget (button, speech bubble, chat window).

Example:
    from modules import factotum
    factotum.register(app)                 # in app.py
    factotum.launcher()                     # fixed bottom-right agent button
    factotum.chat_window()                 # once at layout root
"""

from .callbacks import register
from .panel import agent_widget, chat_window, launcher, message_bubble

__all__ = ["register", "agent_widget", "chat_window", "launcher", "message_bubble"]
