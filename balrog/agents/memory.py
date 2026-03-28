import copy
import re

from balrog.agents.base import BaseAgent


class MemoryAgent(BaseAgent):
    """An agent that maintains a persistent, self-authored memory across steps.

    At each step the agent outputs both a <memory> block and an <action> block.
    The memory is free-form text that the agent rewrites every step. It is
    injected into the prompt outside the sliding history window, so it is never
    evicted. The agent decides what to remember and what to forget.
    """

    def __init__(self, client_factory, prompt_builder):
        super().__init__(client_factory, prompt_builder)
        self.client = client_factory()
        self.memory = None

    def act(self, obs, prev_action=None):
        if prev_action:
            self.prompt_builder.update_action(prev_action)

        self.prompt_builder.update_observation(obs)

        # Inject current memory into the prompt builder's persistent slot
        self.prompt_builder.persistent_memory = self.memory

        messages = self.prompt_builder.get_prompt()

        instructions = (
            "You must output your response in this exact format:\n\n"
            "<memory>\n"
            "Write your updated memory here. Include anything important you have "
            "learned so far: discoveries, failed attempts, current goals, inventory, "
            "map layout, recipe steps, etc. Remove anything no longer relevant. "
            "Keep it concise.\n"
            "</memory>\n"
            "<action>\n"
            "your_action_here\n"
            "</action>"
        )

        if messages and messages[-1].role == "user":
            messages[-1].content += "\n\n" + instructions

        response = self.client.generate(messages)

        memory, action = self._parse_response(response.completion)

        if memory:
            self.memory = memory

        response = response._replace(
            reasoning=memory or self.memory,
            completion=action if action else self._extract_fallback_action(response.completion),
        )
        return response

    def _parse_response(self, text):
        memory_match = re.search(r"<memory>(.*?)</memory>", text, re.DOTALL)
        action_match = re.search(r"<action>(.*?)</action>", text, re.DOTALL)
        memory = memory_match.group(1).strip() if memory_match else None
        action = action_match.group(1).strip() if action_match else None
        return memory, action

    def _extract_fallback_action(self, text):
        """If parsing fails, return the raw text stripped of non-alpha characters."""
        return re.sub(r"[^a-zA-Z\s:]", "", text).strip()

    def reset(self):
        super().reset()
        self.memory = None
