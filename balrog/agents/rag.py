import copy
import re

from balrog.agents.base import BaseAgent
from balrog.agents.memory_store import MemoryStore


class RAGAgent(BaseAgent):
    """An agent that retrieves relevant past observations from memory before acting.

    Uses a TF-IDF memory store to find similar past (observation, action) pairs
    and injects them into the prompt as context, helping the LLM make better
    decisions in long-horizon tasks where important information falls out of
    the sliding context window.
    """

    def __init__(self, client_factory, prompt_builder, top_k=3):
        super().__init__(client_factory, prompt_builder)
        self.memory = MemoryStore(top_k=top_k)
        self._last_obs_text = None

    def act(self, obs, prev_action=None):
        if prev_action:
            self.prompt_builder.update_action(prev_action)
            # Store the previous (observation, action) pair in memory
            if self._last_obs_text:
                self.memory.add(self._last_obs_text, prev_action)

        self.prompt_builder.update_observation(obs)

        # Extract current observation text for retrieval query
        current_text = obs["text"].get("long_term_context", "") + " " + obs["text"].get("short_term_context", "")
        current_text = current_text.strip()
        self._last_obs_text = current_text

        messages = self.prompt_builder.get_prompt()

        # Retrieve relevant memories and build context block
        retrieved = self.memory.retrieve(current_text)
        memory_block = self._format_memories(retrieved)

        instruction = (
            "You always have to output one of the above actions at a time and no other text. "
            "You always have to output an action until the episode terminates."
        )

        if memory_block:
            suffix = f"\n\n{memory_block}\n\n{instruction}"
        else:
            suffix = f"\n\n{instruction}"

        if messages and messages[-1].role == "user":
            messages[-1].content += suffix

        response = self.client.generate(messages)
        final_answer = self._extract_final_answer(response)

        return final_answer

    def _format_memories(self, retrieved):
        if not retrieved:
            return ""
        lines = ["Relevant memories from earlier in this episode:"]
        for i, (obs_text, action) in enumerate(retrieved, 1):
            # Truncate long observations to keep prompt manageable
            truncated = obs_text[:300] + "..." if len(obs_text) > 300 else obs_text
            lines.append(f"  Memory {i}: Observation: {truncated} -> Action taken: {action}")
        return "\n".join(lines)

    def _extract_final_answer(self, answer):
        def filter_letters(input_string):
            return re.sub(r"[^a-zA-Z\s:]", "", input_string)

        final_answer = copy.deepcopy(answer)
        final_answer = final_answer._replace(completion=filter_letters(final_answer.completion))
        return final_answer

    def reset(self):
        super().reset()
        self.memory.clear()
        self._last_obs_text = None
