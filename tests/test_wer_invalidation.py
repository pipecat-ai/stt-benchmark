"""A WER score and its trace belong to one pair of texts, even across reruns."""

import pytest

from stt_benchmark.models import (
    AudioSample,
    BenchmarkResult,
    GroundTruth,
    SemanticWERTrace,
    ServiceName,
    WERMetrics,
)
from stt_benchmark.storage import Database


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "results.db")
    await database.initialize()
    try:
        for i, sample_id in enumerate(("a", "b")):
            await database.insert_sample(
                AudioSample(
                    sample_id=sample_id, audio_path="test.pcm", duration_seconds=1, dataset_index=i
                )
            )
            await database.insert_ground_truth(GroundTruth(sample_id=sample_id, text="room two"))
        yield database
    finally:
        await database.close()


async def _scored(db, sample_id="a", service=ServiceName.DEEPGRAM, model=None):
    key = {"sample_id": sample_id, "service_name": service, "model_name": model}
    result = BenchmarkResult(**key, transcription="room two", audio_duration_seconds=1)
    await db.insert_result(result)
    score = {
        **key,
        "wer": 0,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "reference_words": 2,
    }
    await db.insert_wer_metrics(WERMetrics(**score, judge="test"))
    await db.insert_semantic_wer_trace(
        SemanticWERTrace(
            **score, session_id="test", conversation_trace=[], tool_calls=[], model_used="test"
        )
    )
    return result


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("transcription", ["room three", None])
async def test_rerun_invalidates_only_the_replaced_transcript(db, batch, transcription):
    result = await _scored(db)
    await _scored(db, model="other")
    await _scored(db, service=ServiceName.AZURE)
    await _scored(db, sample_id="b")

    rerun = result.model_copy(update={"transcription": transcription})
    if batch:
        await db.insert_results_batch([rerun])
    else:
        await db.insert_result(rerun)

    # A different service must not reuse the old score for the new words.
    judged = await db.get_judged_transcriptions("test")
    assert {(m.sample_id, m.service_name, m.model_name) for _, m in judged} == {
        ("a", ServiceName.DEEPGRAM, "other"),
        ("a", ServiceName.AZURE, None),
        ("b", ServiceName.DEEPGRAM, None),
    }
    assert await db.get_wer_metrics_count(ServiceName.DEEPGRAM) == 1
    assert await db.get_semantic_wer_trace("a", ServiceName.DEEPGRAM) is None
    assert await db.get_semantic_wer_trace("a", ServiceName.DEEPGRAM, "other") is not None


@pytest.mark.parametrize("edit", [True, False])
async def test_corrected_reference_requires_new_scores_for_all_services(db, edit):
    await _scored(db)
    await _scored(db, service=ServiceName.AZURE, model="other")
    await _scored(db, sample_id="b")

    if edit:
        await db.update_ground_truth_text("a", "room three")
    else:
        await db.insert_ground_truth(GroundTruth(sample_id="a", text="room three"))

    assert [m.sample_id for _, m in await db.get_judged_transcriptions("test")] == ["b"]
    assert [s.sample_id for s in await db.get_samples_without_wer(ServiceName.DEEPGRAM)] == ["a"]
    assert await db.get_semantic_wer_trace("a", ServiceName.AZURE, "other") is None
    assert await db.get_semantic_wer_trace("b", ServiceName.DEEPGRAM) is not None


async def test_unchanged_texts_keep_the_judgment(db):
    result = await _scored(db)
    await db.insert_result(result.model_copy(update={"ttfb_seconds": 0.25}))
    await db.insert_ground_truth(GroundTruth(sample_id="a", text="room two", verified_by="human"))
    assert await db.get_samples_without_wer(ServiceName.DEEPGRAM) == []
    assert await db.get_semantic_wer_trace("a", ServiceName.DEEPGRAM) is not None
