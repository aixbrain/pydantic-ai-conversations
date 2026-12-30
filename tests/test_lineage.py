"""Turn lineage helpers: the loaded tail and its restoration after pydantic-ai merges it."""

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from pydantic_ai_conversations._lineage import is_resumable, loaded_tail, unmerge_loaded_tail


def _req(*parts: ModelRequestPart, run_id: str | None = None) -> ModelRequest:
    return ModelRequest(parts=list(parts), run_id=run_id)


def test_loaded_tail_is_the_trailing_run_of_requests() -> None:
    p1, p2 = _req(UserPromptPart(content='a'), run_id='r1'), _req(UserPromptPart(content='b'), run_id='r2')
    answer = ModelResponse(parts=[TextPart(content='x')], run_id='r0')
    assert loaded_tail([]) == []
    assert loaded_tail([p1, answer]) == []
    assert loaded_tail([answer, p1]) == [p1]
    assert loaded_tail([answer, p1, p2]) == [p1, p2]


def test_unmerge_restores_the_tail_and_leaves_the_remainder_unstamped() -> None:
    old = _req(UserPromptPart(content='old'), run_id='r1')
    new_part = UserPromptPart(content='new')
    merged = ModelRequest(parts=[*old.parts, new_part], instructions='sys', metadata={'source': 'web'})
    messages: list[ModelMessage] = [merged]

    assert unmerge_loaded_tail(messages, [old]) is True

    assert messages[0] is old
    rest = messages[1]
    assert isinstance(rest, ModelRequest) and rest.parts == [new_part] and rest.run_id is None
    assert rest.instructions == 'sys' and rest.metadata == {'source': 'web'}


def test_unmerge_splits_a_request_stamped_with_the_run_and_keeps_its_stamp() -> None:
    # pydantic-ai stamps the merged request with the new run's id before the capability sees it.
    old = _req(UserPromptPart(content='old'), run_id='r1')
    new_part = UserPromptPart(content='new')
    messages: list[ModelMessage] = [ModelRequest(parts=[*old.parts, new_part], run_id='r2')]

    assert unmerge_loaded_tail(messages, [old], run_id='r2') is True

    assert messages[0] is old and messages[0].run_id == 'r1'
    rest = messages[1]
    assert isinstance(rest, ModelRequest) and rest.parts == [new_part] and rest.run_id == 'r2'


def test_unmerge_leaves_a_request_of_another_run_alone() -> None:
    old = _req(UserPromptPart(content='old'), run_id='r1')
    messages: list[ModelMessage] = [ModelRequest(parts=[*old.parts, UserPromptPart(content='new')], run_id='r3')]

    assert unmerge_loaded_tail(messages, [old], run_id='r2') is True and len(messages) == 1


def test_unmerge_restores_two_open_requests() -> None:
    # A continuation of a failed turn that itself failed before answering leaves two.
    first = _req(UserPromptPart(content='a'), run_id='r1')
    second = _req(UserPromptPart(content='b'), run_id='r2')
    new_part = UserPromptPart(content='c')
    answer = ModelResponse(parts=[TextPart(content='x')], run_id='r0')
    messages: list[ModelMessage] = [answer, ModelRequest(parts=[*first.parts, *second.parts, new_part])]

    assert unmerge_loaded_tail(messages, [first, second]) is True

    assert messages[1:3] == [first, second] and messages[3].parts == [new_part]


def test_unmerge_restores_two_open_requests_merged_without_a_new_message() -> None:
    # A resume with an empty list: pydantic-ai merges the two loaded requests on their own.
    first = _req(UserPromptPart(content='a'), run_id='r1')
    second = _req(UserPromptPart(content='b'), run_id='r2')
    messages: list[ModelMessage] = [ModelRequest(parts=[*first.parts, *second.parts])]

    assert unmerge_loaded_tail(messages, [first, second]) is True

    assert messages == [first, second] and messages[0] is first and messages[1] is second


def test_unmerge_restores_a_tool_return_tail() -> None:
    call = ModelResponse(parts=[ToolCallPart(tool_name='t', args={}, tool_call_id='c1')], run_id='r1')
    ret = _req(ToolReturnPart(tool_name='t', content='x', tool_call_id='c1'), run_id='r1')
    new_part = UserPromptPart(content='new')
    messages: list[ModelMessage] = [call, ModelRequest(parts=[*ret.parts, new_part])]

    assert unmerge_loaded_tail(messages, [ret]) is True

    assert messages[1] is ret and messages[2].parts == [new_part]


def test_unmerge_does_nothing_without_a_merge() -> None:
    old = _req(UserPromptPart(content='old'), run_id='r1')
    # The resumed request keeps its stamp: nothing to split.
    resumed: list[ModelMessage] = [old]
    assert unmerge_loaded_tail(resumed, [old]) is True and resumed == [old]
    # A separately passed prompt sits in its own request, stamped or not.
    for run_id in ('r2', None):
        unsent = _req(UserPromptPart(content='new'), run_id=run_id)
        separate: list[ModelMessage] = [old, unsent]
        assert unmerge_loaded_tail(separate, [old], run_id='r2') is True
        assert len(separate) == 2 and separate[0] is old and separate[1] is unsent
    # No tail (the history ended in a response): the client's request is left alone.
    fresh: list[ModelMessage] = [_req(UserPromptPart(content='new'))]
    assert unmerge_loaded_tail(fresh, []) is True and len(fresh) == 1


def test_unmerge_reports_a_loaded_part_it_cannot_find() -> None:
    old, second = _req(UserPromptPart(content='old'), run_id='r1'), _req(UserPromptPart(content='second'), run_id='r2')
    changed: list[ModelMessage] = [_req(UserPromptPart(content='OLD'), UserPromptPart(content='new'))]
    assert unmerge_loaded_tail(changed, [old]) is False and len(changed) == 1
    # What is still there goes back to its request.
    removed: list[ModelMessage] = [_req(*old.parts, UserPromptPart(content='new'))]
    assert unmerge_loaded_tail(removed, [old, second]) is False and removed[0] is old and len(removed) == 2


def test_unmerge_finds_loaded_parts_behind_new_ones() -> None:
    # pydantic-ai puts the tool returns of a merged request first.
    old = _req(UserPromptPart(content='old'), run_id='r1')
    new = [ToolReturnPart(tool_name='t', content='x', tool_call_id='c1'), UserPromptPart(content='new')]
    messages: list[ModelMessage] = [_req(new[0], *old.parts, new[1])]
    assert unmerge_loaded_tail(messages, [old]) is True
    assert messages[0] is old and messages[1].parts == new


def test_unmerge_gives_a_rerendered_system_prompt_to_the_loaded_request() -> None:
    old = ModelRequest(parts=[SystemPromptPart(content='monday'), UserPromptPart(content='old')], run_id='r1')
    rendered, own = SystemPromptPart(content='tuesday'), SystemPromptPart(content='own')
    new_part = UserPromptPart(content='new')
    messages: list[ModelMessage] = [ModelRequest(parts=[rendered, old.parts[1], own, new_part])]
    assert unmerge_loaded_tail(messages, [old]) is True
    assert messages[0].parts == [rendered, old.parts[1]] and messages[0].run_id == 'r1'
    assert messages[1].parts == [own, new_part]


def test_unmerge_matches_equal_parts() -> None:
    old_part = UserPromptPart(content='old')
    old = _req(old_part, run_id='r1')
    copy = UserPromptPart(content='old', timestamp=old_part.timestamp)  # equal, not identical
    messages: list[ModelMessage] = [ModelRequest(parts=[copy, UserPromptPart(content='new')])]
    assert unmerge_loaded_tail(messages, [old]) is True and messages[0] is old


def test_unmerge_restores_only_the_tail_requests_that_were_merged() -> None:
    # Requests with differing instructions stay apart, so only the last open request is merged.
    first = ModelRequest(parts=[UserPromptPart(content='a')], run_id='r2', instructions='one')
    second = ModelRequest(parts=[UserPromptPart(content='b')], run_id='r3')
    new_part = UserPromptPart(content='c')
    messages: list[ModelMessage] = [first, ModelRequest(parts=[*second.parts, new_part], instructions='two')]

    assert unmerge_loaded_tail(messages, [first, second]) is True

    assert messages[0] is first and messages[1] is second
    assert len(messages) == 3 and messages[2].parts == [new_part] and messages[2].run_id is None


def _call(*call_ids: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name='t', args={}, tool_call_id=call_id) for call_id in call_ids])


def _return(call_id: str) -> ModelRequest:
    return _req(ToolReturnPart(tool_name='t', content='x', tool_call_id=call_id))


def test_an_answered_turn_is_resumable_while_a_call_of_its_last_response_is_open() -> None:
    assert is_resumable([_call('a', 'b'), _return('a')], answered=True)
    assert not is_resumable([_call('a', 'b'), _return('a'), _return('b')], answered=True)


def test_calls_left_open_by_an_earlier_pause_do_not_make_a_later_answer_resumable() -> None:
    skipped = [_call('a'), _req(UserPromptPart(content='never mind'))]
    assert not is_resumable([*skipped, _call('final'), _return('final')], answered=True)
