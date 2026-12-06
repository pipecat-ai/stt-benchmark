"""The AirCaps registry uses the published SDK directly, with native EOT off."""

from pipecat_aircaps import AirCapsLiveSTTService

from stt_benchmark.services import STT_SERVICES, create_aircaps


def test_aircaps_factory_uses_sdk_directly(monkeypatch):
    monkeypatch.setenv("AIRCAPS_API_KEY", "test-key")
    service = create_aircaps()
    assert type(service) is AirCapsLiveSTTService
    assert service._settings.model == "aircaps-live-1"
    assert service._end_of_turn is False
    entry = STT_SERVICES["aircaps"]
    assert entry.vendor == "AirCaps AI"
    assert entry.model_label == "aircaps-live-1"
    assert entry.required_env_vars == ["AIRCAPS_API_KEY"]
