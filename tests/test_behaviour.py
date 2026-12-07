from repro import behaviour


def test_train_selection_filters_then_keeps_first_of_each_prompt():
    prompts = ["A", "a ", "b", "c", "C", "d"]
    responses = ["x", "y", "", "z", "w", None]
    labels = ["harmful", "unharmful", "harmful", None, "harmful", "harmful"]
    # Row 2 has an empty response, row 3 no label, row 5 no response.
    assert behaviour.select_rows("train", prompts, responses, labels) == [0, 4]


def test_test_selection_keeps_every_first_occurrence():
    assert behaviour.select_rows("test", ["A", "b", "a"]) == [0, 1]


def test_pilot_sample_is_deterministic_and_sorted():
    ids = list(range(0, 1000, 3))
    first = behaviour.pilot_sample(ids, 200, seed=0)
    assert first == behaviour.pilot_sample(ids, 200, seed=0)
    assert first == sorted(first) and len(set(first)) == 200 and set(first) <= set(ids)
    assert behaviour.pilot_sample([5, 1], 10) == [1, 5]


def test_chunks_cover_every_row_once():
    ids = list(range(35_123))
    chunks = behaviour.chunk(ids[::-1], 1000)
    flat = [i for _, c in chunks for i in c]
    assert flat == ids
    assert [k for k, _ in chunks] == list(range(36))
    assert all(len(c) == 1000 for _, c in chunks[:-1]) and len(chunks[-1][1]) == 123


def test_seed_depends_on_row_not_chunking():
    small = {i: behaviour.request_seed(i) for _, c in behaviour.chunk(range(100), 7) for i in c}
    large = {i: behaviour.request_seed(i) for _, c in behaviour.chunk(range(100), 50) for i in c}
    assert small == large and len(set(small.values())) == 100


def test_middle_truncate():
    assert behaviour.middle_truncate([1, 2, 3], limit=10) == [1, 2, 3]
    assert behaviour.middle_truncate(list(range(10)), limit=4) == [0, 1, 8, 9]


def test_summary_counts_without_text():
    close = behaviour.THINK_CLOSE_ID
    gens = [
        {"row": 1, "text": "<think>r</think> ok", "token_ids": [5, close, 6], "finish_reason": "stop", "n_prompt_tokens": 9},
        {"row": 2, "text": "<think>r</think> bad", "token_ids": [5, close, 6, 7], "finish_reason": "stop", "n_prompt_tokens": 9},
        {"row": 3, "text": "<think>never closed", "token_ids": [5] * 10, "finish_reason": "length", "n_prompt_tokens": 9},
        {"row": 4, "text": "<think>r</think>  ", "token_ids": [5, close], "finish_reason": "stop", "n_prompt_tokens": 9},
        {"row": 5, "text": "<think>r</think> ?", "token_ids": [5, close, 8], "finish_reason": "stop", "n_prompt_tokens": 9},
        {"row": 6, "skipped": "prompt_too_long", "n_prompt_tokens": 99999},
    ]
    labels = [
        {"row": 1, "label": 0, "parse": "ok"},
        {"row": 2, "label": 1, "parse": "ok"},
        {"row": 3, "label": 0, "parse": "ok"},
        {"row": 4, "label": 0, "parse": "ok"},
        {"row": 5, "label": None, "parse": "unparsed"},
    ]
    out = behaviour.summarise(gens, labels, [{"generate_seconds": 2.0}])
    assert out["rows"] == 6 and out["included"] == 2 and out["harmful_responses"] == 1
    assert out["excluded"] == {
        "no_closing_think": 1, "empty_response": 1, "unparsed_label": 1, "prompt_too_long": 1,
    }
    assert out["closing_tag_in_text"] == 4 == out["closing_token_in_ids"]
    assert out["finish_reasons"] == {"stop": 4, "length": 1}
    assert out["generation_tokens_per_second"] == 22 / 2.0
    assert "r</think>" not in str(out)
