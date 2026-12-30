"""A run that settled one tool call and pauses on another: what its turn stores and how it goes on."""

from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast
from uuid import uuid4

import asyncpg
import pytest
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_app_factory import AgentError, AppDeps, UserContext
from pydantic_ai_harness.media import PostgresPool
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, InMemoryStepStore, StepPersistence, StepStore

from pydantic_ai_conversations import (
    ConversationsCapability,
    ConversationsFeature,
    FailureDescriber,
    InMemoryConversationRegistry,
    NewMessagesPreparer,
    PreparingStepStore,
    TranscriptTurn,
    agent_error_mapper,
    build_namespace,
    parse_scope,
)
from pydantic_ai_conversations._loader import load_transcript
from pydantic_ai_conversations.mongo import MongoConversationStepStore
from pydantic_ai_conversations.postgres import PostgresConversationStepStore
from pydantic_ai_conversations.sqlite import SqliteConversationStepStore
from pydantic_ai_conversations.stores import SnapshotPreparer

SCOPE = parse_scope(('user.tenant_id', 'user.user_id'))
USER = UserContext(user_id='alice', tenant_id='t1')
NAMESPACE = build_namespace(SCOPE, USER, {})


def _parts(messages: Sequence[ModelMessage]) -> list[list[str]]:
    """Each message as `kind:tool_call_id`, or the kind alone for a part without a call id."""
    return [
        [':'.join(filter(None, (p.part_kind, getattr(p, 'tool_call_id', None)))) for p in m.parts] for m in messages
    ]


def _returns(messages: Sequence[ModelMessage]) -> dict[str, object]:
    return {p.tool_call_id: p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)}


@dataclass
class Chat:
    """An agent that reads a note and asks to write one in a single response, then answers."""

    capabilities: list[AbstractCapability[AppDeps]]
    registry: InMemoryConversationRegistry
    store: StepStore
    calls: tuple[str, ...] = ('read_note', 'write_note')
    ran: list[str] = field(default_factory=list[str])
    seen: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])

    def __post_init__(self) -> None:
        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.seen.append(list(messages))
            if any(isinstance(message, ModelResponse) for message in messages):
                return ModelResponse(parts=[TextPart(content='done')])
            return ModelResponse(
                parts=[ToolCallPart(tool_name=name, args={}, tool_call_id=name) for name in self.calls]
            )

        self.agent: Agent[AppDeps, str | DeferredToolRequests] = Agent(
            FunctionModel(model_fn),
            deps_type=AppDeps,
            output_type=[str, DeferredToolRequests],
            capabilities=self.capabilities,
        )

        @self.agent.tool_plain
        def read_note() -> str:
            self.ran.append('read_note')
            return 'the note'

        @self.agent.tool_plain(requires_approval=True)
        def write_note() -> str:
            self.ran.append('write_note')
            return 'written'

    async def pause(self) -> None:
        run = await self.agent.run(
            'note this', deps=AppDeps(user=USER, extras={}), conversation_id='c1', run_id='paused'
        )
        assert isinstance(run.output, DeferredToolRequests)

    async def go_on(
        self, run_id: str, *, previous: str = 'paused', message: str | None = None, approved: bool | None = None
    ) -> object:
        """A run naming `previous`, sent as a UI adapter does: a new message arrives in `message_history`."""
        run = await self.agent.run(
            deps=AppDeps(user=USER, extras={'previous_run_id': previous}),
            conversation_id='c1',
            run_id=run_id,
            message_history=[ModelRequest(parts=[UserPromptPart(content=message)])] if message else [],
            deferred_tool_results=None if approved is None else DeferredToolResults(approvals={'write_note': approved}),
        )
        return run.output

    async def turns(self) -> dict[str, TranscriptTurn]:
        records = await self.registry.list_turns(NAMESPACE, 'c1')
        return {turn.run_id: turn for turn in await load_transcript(self.store, conversation_id='c1', turns=records)}


def _chat(
    store: StepStore | None = None,
    *,
    preparers: Sequence[SnapshotPreparer] = (),
    calls: tuple[str, ...] = ('read_note', 'write_note'),
    describe_failure: FailureDescriber | None = None,
) -> Chat:
    registry, store = InMemoryConversationRegistry(), store or InMemoryStepStore()
    feature = ConversationsFeature(
        registry=registry, step_store=store, snapshot_preparers=preparers, describe_failure=describe_failure
    )
    return Chat(feature.capabilities(), registry, store, calls)


@asynccontextmanager
async def _backend(name: str, request: pytest.FixtureRequest, tmp_path: Path) -> AsyncGenerator[StepStore]:
    if name == 'sqlite':
        store = SqliteConversationStepStore(tmp_path / 'app.db', max_snapshots_per_run=1)
        yield store
        await store.close()
    elif name == 'mongodb':
        yield MongoConversationStepStore(db_url=request.getfixturevalue('mongo_url'), database=uuid4().hex)
    elif name == 'postgres':
        async with asyncpg.create_pool(request.getfixturevalue('postgres_dsn')) as pool:
            yield PostgresConversationStepStore(cast(PostgresPool, pool), table=f't_{uuid4().hex[:8]}')
    else:
        yield InMemoryStepStore()


@pytest.mark.parametrize('backend', ['memory', 'sqlite', 'mongodb', 'postgres'])
async def test_an_approval_continues_a_turn_that_already_settled_another_call(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    async with _backend(backend, request, tmp_path) as store:
        chat = _chat(store)
        await chat.pause()
        assert await chat.go_on('approved', approved=True) == 'done'

        assert chat.ran == ['read_note', 'write_note']
        assert _returns(chat.seen[-1]) == {'read_note': 'the note', 'write_note': 'written'}
        turns = await chat.turns()
        assert _parts(turns['paused'].messages) == [
            ['user-prompt'],
            ['tool-call:read_note', 'tool-call:write_note'],
            ['tool-return:read_note'],
        ]
        assert _parts(turns['approved'].messages) == [['tool-return:write_note'], ['text']]


async def test_a_denial_continues_the_turn_with_the_settled_result() -> None:
    chat = _chat()
    await chat.pause()
    assert await chat.go_on('denied', approved=False) == 'done'

    assert chat.ran == ['read_note']
    assert _returns(chat.seen[-1])['read_note'] == 'the note'


async def test_a_new_message_past_the_pause_shows_the_model_the_settled_result() -> None:
    chat = _chat()
    await chat.pause()
    assert await chat.go_on('next', message='never mind') == 'done'

    assert _returns(chat.seen[-1])['read_note'] == 'the note'
    assert _parts((await chat.turns())['next'].messages) == [['user-prompt'], ['text']]


async def test_a_resume_without_an_answer_pauses_again_and_runs_no_settled_call_twice() -> None:
    chat = _chat()
    await chat.pause()
    assert isinstance(await chat.go_on('again'), DeferredToolRequests)
    assert chat.ran == ['read_note']

    assert await chat.go_on('approved', previous='again', approved=True) == 'done'
    assert chat.ran == ['read_note', 'write_note']


async def test_the_listing_counts_the_settled_result_of_a_paused_turn() -> None:
    chat = _chat()
    await chat.pause()

    meta = await chat.registry.get(NAMESPACE, 'c1')
    assert meta is not None and meta.message_count == len((await chat.turns())['paused'].messages) == 3


async def test_a_pause_without_a_settled_call_is_not_saved_again() -> None:
    """The snapshot `StepPersistence` took after the response already holds the whole turn."""
    store = InMemoryStepStore()
    await _chat(store, calls=('write_note',)).pause()

    saved = await store.list_snapshots(run_id='paused', include_interrupted=True)
    assert [_parts(snapshot.messages) for snapshot in saved] == [
        [['user-prompt']],
        [['user-prompt'], ['tool-call:write_note']],
    ]


class _Redact:
    """Blanks every tool result before it is stored."""

    def prepare_snapshot(self, snapshot: ContinuableSnapshot) -> ContinuableSnapshot:
        messages: list[ModelMessage] = [
            replace(m, parts=[replace(p, content='***') if isinstance(p, ToolReturnPart) else p for p in m.parts])
            if isinstance(m, ModelRequest)
            else m
            for m in snapshot.messages
        ]
        return replace(snapshot, messages=messages)


async def test_the_features_preparers_see_the_end_of_a_paused_turn() -> None:
    chat = _chat(preparers=[_Redact()])
    await chat.pause()

    assert _returns((await chat.turns())['paused'].messages) == {'read_note': '***'}


def _by_hand(*preparers: SnapshotPreparer, bare: bool = False) -> Chat:
    """Composed without the feature; `bare` gives the capability the store without the write seam."""
    registry, store = InMemoryConversationRegistry(), InMemoryStepStore()
    seam = PreparingStepStore(store, [NewMessagesPreparer(), *preparers])
    capabilities: list[AbstractCapability[AppDeps]] = [
        ConversationsCapability[AppDeps](registry=registry, step_store=store if bare else seam, scope=SCOPE),
        StepPersistence(store=seam, capture_frontier=True),
    ]
    return Chat(capabilities, registry, store)


async def test_a_capability_composed_by_hand_saves_the_pause_through_the_preparers() -> None:
    chat = _by_hand(_Redact())
    await chat.pause()

    assert _returns((await chat.turns())['paused'].messages) == {'read_note': '***'}


async def test_a_pause_is_not_saved_past_the_write_seam(caplog: pytest.LogCaptureFixture) -> None:
    chat = _by_hand(_Redact(), bare=True)
    await chat.pause()

    assert _returns((await chat.turns())['paused'].messages) == {}
    assert 'step_store is not a PreparingStepStore' in caplog.text


async def test_a_pause_is_saved_to_the_conversations_store_beside_another_step_persistence() -> None:
    registry, store, other = InMemoryConversationRegistry(), InMemoryStepStore(), InMemoryStepStore()
    feature = ConversationsFeature(registry=registry, step_store=store)
    chat = Chat([StepPersistence(id='audit', store=other), *feature.capabilities()], registry, store)
    await chat.pause()

    assert await chat.go_on('approved', approved=True) == 'done'
    assert chat.ran == ['read_note', 'write_note']
    assert await other.latest_snapshot(run_id='paused', include_interrupted=True) is None


async def test_a_resume_that_adds_nothing_saves_no_snapshot() -> None:
    chat = _by_hand()
    await chat.pause()
    await chat.go_on('again')

    assert await chat.store.latest_snapshot(run_id='again', include_interrupted=True) is None


class _FailsAtThePause(InMemoryStepStore):
    """Refuses the save that holds the end of a paused turn, as a short outage would."""

    transient_errors = (OSError,)

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        if snapshot.state == 'interrupted' and isinstance(snapshot.messages[-1], ModelRequest):
            raise OSError('down')
        await super().save_snapshot(snapshot)


async def test_a_pause_that_cannot_be_saved_resolves_the_turn_to_failed() -> None:
    chat = _chat(_FailsAtThePause(), describe_failure=agent_error_mapper())
    with pytest.raises(AgentError) as exc_info:
        await chat.pause()

    assert exc_info.value.code == 'conversations/unavailable'
    (record,) = await chat.registry.list_turns(NAMESPACE, 'c1')
    assert record.phase == 'failed'
    assert record.error is not None and record.error.code == 'conversations/unavailable'
