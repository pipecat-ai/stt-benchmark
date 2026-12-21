"""Offline unit tests for the PyAI Hear STT service adapter."""

import asyncio
import json
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from pipecat.evals.suite import EvalManifest
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.services.stt_service import STTService, WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.workers.runner import WorkerRunner
from pipecat_pyai import PyAISTTService

from stt_benchmark.config import reset_config
from stt_benchmark.evals.collector import SAMPLE_KEY, STTErrorObserver
from stt_benchmark.evals.manifest import write_suite
from stt_benchmark.models import AudioSample, ServiceName
from stt_benchmark.observers.metrics_collector import MetricsCollectorObserver
from stt_benchmark.observers.transcription_collector import TranscriptionCollectorObserver
from stt_benchmark.reporting.readme_table import (
    README_TABLE_END,
    README_TABLE_START,
    parse_table_rows,
    upsert_readme_rows,
)
from stt_benchmark.services import (
    STT_SERVICES,
    create_pyai,
    create_stt_service,
    get_available_services,
    get_display_names,
    get_service_definition,
    is_service_available,
    parse_service_name,
    parse_services_arg,
)


class _FakeHearWebSocket:
    """In-memory mock of the PyAI Hear streaming WebSocket."""

    def __init__(self, *, commit_messages: list[dict] | None = None) -> None:
        self.sent: list[bytes | str] = []
        self.closed = False
        self._commit_messages = commit_messages or []
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, value: bytes | str) -> None:
        self.sent.append(value)
        if isinstance(value, str):
            payload = json.loads(value)
            if payload.get("type") == "commit":
                for message in self._commit_messages:
                    await self._queue.put(json.dumps(message))

    async def close(self) -> None:
        self.closed = True
        await self._queue.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    """Ensure every test starts from a clean config with no ambient PYAI_API_KEY."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYAI_API_KEY", raising=False)
    reset_config()
    yield
    reset_config()


def test_pyai_service_registration_and_cli_parsing():
    assert ServiceName.PYAI == "pyai"
    assert "pyai" in STT_SERVICES

    definition = get_service_definition("pyai")
    assert definition.factory is create_pyai
    assert definition.vendor == "PyAI"
    assert definition.model_label == "pyai-hear"
    assert definition.required_env_vars == ["PYAI_API_KEY"]
    assert definition.needs_aiohttp is False
    assert definition.is_current is True

    assert parse_service_name("pyai") is ServiceName.PYAI
    assert parse_service_name("PYAI") is ServiceName.PYAI
    assert parse_services_arg("pyai,deepgram") == [ServiceName.PYAI, ServiceName.DEEPGRAM]
    assert get_display_names([ServiceName.PYAI]) == {"pyai": "PyAI"}


def test_pyai_missing_api_key_validation():
    assert is_service_available("pyai") is False
    assert ServiceName.PYAI not in get_available_services()

    with pytest.raises(ValueError, match="PYAI_API_KEY"):
        create_pyai()

    with pytest.raises(ValueError, match="PYAI_API_KEY"):
        create_stt_service(ServiceName.PYAI)


def test_pyai_loads_api_key_from_env_and_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("PYAI_API_KEY=pyai_dotenv_test_key\n")
    reset_config()

    assert is_service_available("pyai") is True
    assert ServiceName.PYAI in get_available_services()

    service = create_stt_service(ServiceName.PYAI)
    assert isinstance(service, PyAISTTService)
    assert isinstance(service, WebsocketSTTService)
    assert isinstance(service, STTService)
    assert service._client.api_key == "pyai_dotenv_test_key"

    # Environment variable takes precedence over .env via pydantic-settings.
    monkeypatch.setenv("PYAI_API_KEY", "pyai_env_override_key")
    reset_config()
    override_service = create_pyai()
    assert isinstance(override_service, PyAISTTService)
    assert override_service._client.api_key == "pyai_env_override_key"


def test_pyai_factory_pins_model_language_and_endpoint(monkeypatch):
    monkeypatch.setenv("PYAI_API_KEY", "pyai_test_unit_key")
    reset_config()

    service = create_pyai()
    assert isinstance(service, PyAISTTService)
    assert service._model_name == "pyai-hear"
    assert service._settings.model == "pyai-hear"
    assert service._language == "en"
    assert service._settings.language == Language.EN
    assert service._client.base_url == "https://api.pyai.com"


async def test_pyai_pipeline_streams_audio_commits_on_vad_and_collects_final(monkeypatch):
    monkeypatch.setenv("PYAI_API_KEY", "pyai_test_unit_key")
    reset_config()

    fake_ws = _FakeHearWebSocket(
        commit_messages=[
            {"type": "partial", "text": "book a"},
            {"type": "speech_final", "text": "book a table"},
            {
                "type": "final",
                "text": "Book a table for two.",
                "endpoint_reason": "client_commit",
            },
        ]
    )
    stt = create_stt_service(ServiceName.PYAI)
    assert stt.can_generate_metrics() is True
    transcripts = TranscriptionCollectorObserver()
    metrics = MetricsCollectorObserver()
    errors = STTErrorObserver()
    transcripts.set_current_sample(SAMPLE_KEY)
    metrics.set_current_sample(SAMPLE_KEY)

    worker = PipelineWorker(
        Pipeline([stt]),
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_in_channels=1,
            enable_metrics=True,
        ),
        observers=[transcripts, metrics, errors],
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    with patch(
        "pipecat_pyai.stt.websockets.connect",
        new=AsyncMock(return_value=fake_ws),
    ) as connect_mock:
        run_task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.05)
        await worker.queue_frame(VADUserStartedSpeakingFrame())
        await worker.queue_frame(
            InputAudioRawFrame(audio=b"\x01\x02" * 320, sample_rate=16000, num_channels=1)
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(run_task, timeout=5)

    connect_mock.assert_awaited_once()
    ws_url = connect_mock.call_args.args[0]
    parsed = urlsplit(ws_url)
    query = parse_qs(parsed.query)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.pyai.com"
    assert parsed.path == "/v1/audio/transcriptions/stream"
    assert query == {
        "protocol": ["pyai-hear-v1"],
        "model": ["pyai-hear"],
        "sample_rate": ["16000"],
        "encoding": ["pcm16"],
        "interim_results": ["true"],
        "language": ["en"],
    }
    assert connect_mock.call_args.kwargs["subprotocols"] == [
        "pyai.v1",
        "pyai-key.pyai_test_unit_key",
    ]

    assert any(isinstance(item, bytes) and len(item) == 640 for item in fake_ws.sent)
    assert json.dumps({"type": "commit"}) in fake_ws.sent
    assert fake_ws.closed is True
    assert transcripts.get_transcription_for_sample(SAMPLE_KEY) == "Book a table for two."
    assert metrics.ttfb_by_sample[SAMPLE_KEY] > 0.0
    assert errors.errors == []


async def test_pyai_stream_error_is_captured_by_stt_error_observer(monkeypatch):
    monkeypatch.setenv("PYAI_API_KEY", "pyai_test_unit_key")
    reset_config()

    fake_ws = _FakeHearWebSocket(
        commit_messages=[
            {
                "type": "error",
                "code": "recognition_interrupted",
                "message": "upstream recognition error",
            }
        ]
    )
    stt = create_stt_service(ServiceName.PYAI)
    errors = STTErrorObserver()

    worker = PipelineWorker(
        Pipeline([stt]),
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_in_channels=1,
            enable_metrics=True,
        ),
        observers=[errors],
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    with patch(
        "pipecat_pyai.stt.websockets.connect",
        new=AsyncMock(return_value=fake_ws),
    ):
        run_task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.05)
        await worker.queue_frame(VADUserStartedSpeakingFrame())
        await worker.queue_frame(
            InputAudioRawFrame(audio=b"\x00\x01" * 160, sample_rate=16000, num_channels=1)
        )
        await worker.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
        await asyncio.sleep(0.1)
        await runner.cancel()
        await asyncio.wait_for(run_task, timeout=5)

    assert errors.first == "PyAI Hear stream error."


def test_pyai_manifest_and_readme_table_compatibility(tmp_path):
    pcm_path = tmp_path / "sample-0.pcm"
    pcm_path.write_bytes(np.zeros(16000, dtype=np.int16).tobytes())
    sample = AudioSample(
        sample_id="sample-0",
        audio_path=str(pcm_path),
        duration_seconds=1.0,
        dataset_index=0,
    )

    manifest_path = write_suite(tmp_path / "run", {ServiceName.PYAI: [sample]}, concurrency=1)
    manifest = EvalManifest.load(manifest_path)
    assert [(run.label, run.scenario) for run in manifest.runs] == [("pyai", "pyai/sample-0")]
    assert manifest.runs[0].runner_body == {"service": "pyai", "vad_stop_secs": 0.2}

    readme = tmp_path / "README.md"
    readme.write_text(
        f"{README_TABLE_START}\n"
        "| Vendor | Model | Transcripts | Perfect | WER Mean | Pooled WER "
        "| TTFS Median | TTFS P95 | TTFS P99 |\n"
        "|--------|-------|-------------|---------|----------|------------"
        "|-------------|----------|----------|\n"
        "| OpenAI | gpt-4o-transcribe | 99.9% | 82.4% | 2.11% | 2.05% | 782ms | 1058ms | 1298ms |\n"
        "| Rime | N/A | 99.9% | 85.1% | 1.09% | 1.10% | 257ms | 294ms | 333ms |\n"
        f"{README_TABLE_END}\n"
    )

    defn = get_service_definition("pyai")
    written = upsert_readme_rows(
        readme,
        [
            (
                defn,
                {
                    "success_rate": 100.0,
                    "perfect_pct": 90.0,
                    "wer_mean": 0.75,
                    "pooled_wer": 0.70,
                    "ttfb_median": 250.0,
                    "ttfb_p95": 320.0,
                    "ttfb_p99": 380.0,
                },
            )
        ],
    )
    assert written == ["PyAI — pyai-hear"]
    rows = parse_table_rows(readme.read_text())
    assert [(r["vendor"], r["model"]) for r in rows] == [
        ("OpenAI", "gpt-4o-transcribe"),
        ("PyAI", "pyai-hear"),
        ("Rime", "N/A"),
    ]
