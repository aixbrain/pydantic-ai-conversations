"""Continuing failed turns, over every way a prompt and a system prompt can reach the run.

pydantic-ai merges the loaded prompts of failed turns into one request and may re-render its system
prompt, so what the run added has to be told apart from what was loaded. Whatever the combination, a
turn stores only its own messages and the model reads every prompt once.
"""

import itertools
from collections import Counter

import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import ReinjectSystemPrompt
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_app_factory import AppDeps, UserContext
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepPersistence

from pydantic_ai_conversations._capability import ConversationsCapability
from pydantic_ai_conversations._loader import load_transcript
from pydantic_ai_conversations.registry import InMemoryConversationRegistry
from pydantic_ai_conversations.scope import parse_scope
from pydantic_ai_conversations.stores import NewMessagesPreparer, PreparingStepStore

SCOPE = parse_scope(('user.tenant_id', 'user.user_id'))
DELIVERIES = ('separate', 'in_history', 'last_turn_without')
SYSTEM_PROMPTS = ('none', 'static', 'dynamic', 'static_reinjected', 'dynamic_reinjected')
INSTRUCTIONS = ('none', 'constant', 'changing')
FAILURES = (1, 2, 3)
TOOL_ROUNDS = (False, True)


def _texts(messages: list[ModelMessage], part_type: type[SystemPromptPart] | type[UserPromptPart]) -> list[object]:
    return [part.content for message in messages for part in message.parts if isinstance(part, part_type)]


@pytest.mark.parametrize(
    ('delivery', 'system_prompt', 'instructions', 'failures', 'tool_round'),
    list(itertools.product(DELIVERIES, SYSTEM_PROMPTS, INSTRUCTIONS, FAILURES, TOOL_ROUNDS)),
)
async def test_a_turn_after_failed_ones_stores_only_its_own_messages(
    delivery: str, system_prompt: str, instructions: str, failures: int, tool_round: bool
) -> None:
    """The first `failures` turns fail and the last one answers; with `tool_round`, the first and
    the last turn call a tool before that."""
    store = InMemoryStepStore()
    last = failures + 1
    turn = 0
    seen: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        if tool_round and turn in (1, last) and len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id=f'call-{turn}')])
        if turn < last:
            raise RuntimeError('boom')
        return ModelResponse(parts=[TextPart(content='ok')])

    agent = Agent(
        FunctionModel(model_fn),
        deps_type=AppDeps,
        system_prompt='system' if system_prompt.startswith('static') else (),
        capabilities=[
            ConversationsCapability[AppDeps](registry=InMemoryConversationRegistry(), step_store=store, scope=SCOPE),
            StepPersistence(store=PreparingStepStore(store, [NewMessagesPreparer()]), capture_frontier=True),
        ],
    )
    if system_prompt.startswith('dynamic'):
        agent.system_prompt(dynamic=True)(lambda: f'system {turn}')
    if instructions != 'none':
        agent.instructions(lambda: f'instructions {turn}' if instructions == 'changing' else 'instructions')
    agent.tool_plain(name='lookup')(lambda: 'found')

    sent: dict[str, list[object]] = {}
    for turn in range(1, last + 1):
        prompt = None if delivery == 'last_turn_without' and turn == last else f'prompt {turn}'
        in_history = delivery == 'in_history'
        extras = {'previous_run_id': f'run-{turn - 1}'} if turn > 1 else {}
        sent[f'run-{turn}'] = [prompt] if prompt else []
        seen.clear()
        run = agent.run(
            None if in_history else prompt,
            message_history=[ModelRequest(parts=[UserPromptPart(content=f'prompt {turn}')])] if in_history else None,
            deps=AppDeps(user=UserContext(user_id='alice', tenant_id='t1'), extras=extras),
            conversation_id='c1',
            run_id=f'run-{turn}',
            # What the UI adapters add for `manage_system_prompt='server'`.
            capabilities=[ReinjectSystemPrompt(replace_existing=True)] if system_prompt.endswith('reinjected') else [],
        )
        if turn < last:
            with pytest.raises(RuntimeError, match='boom'):
                await run
        else:
            await run
        expected_system = ['system' if system_prompt.startswith('static') else f'system {turn}']
        if system_prompt == 'none' or (in_history and not system_prompt.endswith('reinjected')):
            expected_system = []  # pydantic-ai adds none to a run that brings its own `message_history`
        for messages in seen:
            assert _texts(messages, UserPromptPart) == list(itertools.chain(*sent.values()))
            assert _texts(messages, SystemPromptPart) == expected_system

    turns = await load_transcript(store, conversation_id='c1')
    stored = {turn.run_id: turn.messages for turn in turns}
    assert {run_id: _texts(messages, UserPromptPart) for run_id, messages in stored.items()} == {
        run_id: prompts for run_id, prompts in sent.items() if run_id in stored
    }
    assert all(message.run_id == run_id for run_id, messages in stored.items() for message in messages)
    returns = Counter(
        (run_id, part.tool_call_id)
        for run_id, messages in stored.items()
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )
    assert returns == (Counter([('run-1', 'call-1'), (f'run-{last}', f'call-{last}')]) if tool_round else Counter())
