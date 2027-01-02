"""Episode boundaries in the policy server, without the CUDA scheduler."""

from types import SimpleNamespace

import pytest
import torch

from duort.models.base import SlowBackbone
from duort.serve import DEFAULT_SERVER_PROMPT, DuoRTPolicyServer


class _StatefulSlow(SlowBackbone):
    def __init__(self):
        super().__init__()
        self._init_prompt_ring(1, 1, 1, torch.device("cpu"))
        self.resets = []

    def set_prompt(self, prompt, *, stream_id, busy_rows=(-1, -1), reset_episode=False):
        self.resets.append(reset_episode)


def _server(slow, mode):
    engine = SimpleNamespace(
        num_streams=1,
        horizon_steps=1,
        slow_obs_shape=(1,),
        fast_obs_shape=(),
        _fast_spec=SimpleNamespace(fast_obs_is_noise=True),
        _slow_stage0_for_stream=lambda sid: slow,
        set_prompt=slow.set_prompt,
        should_refresh_slow=lambda sid: True,
        infer_chunk=lambda *args, **kwargs: torch.zeros(1, 1),
    )
    return DuoRTPolicyServer(engine, model_id="test", mode=mode, idle_evict_s=0)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("boundary", ["reset", "disconnect", "evict"])
def test_same_prompt_new_episode(mode, boundary):
    slow = _StatefulSlow()
    server = _server(slow, mode)
    obs = {"slow_obs": torch.ones(1), "prompt": DEFAULT_SERVER_PROMPT}
    server.infer_for_conn(obs, conn_id=1)
    assert slow.resets == []  # A cold stream can use the pre-packed default slot.
    server.infer_for_conn(obs, conn_id=1)
    assert slow.resets == []

    if boundary == "reset":
        next_conn, first_obs = 1, {**obs, "reset": True}
    elif boundary == "disconnect":
        server._release_conn(1)
        next_conn, first_obs = 2, obs
    elif boundary == "evict":
        next_conn, first_obs = 2, obs
    server.infer_for_conn(first_obs, conn_id=next_conn)
    assert slow.resets == [True]
    server.infer_for_conn(obs, conn_id=next_conn)
    assert slow.resets == [True]  # A synchronous refresh must keep the new history.


def test_reset_reaches_prompt_wrapper():
    class Wrapped(_StatefulSlow):
        def set_prompt(self, prompt, **kwargs):
            super().set_prompt(prompt, **kwargs)

    slow = Wrapped()
    server = _server(slow, "async")
    server.infer_for_conn({"slow_obs": torch.ones(1), "reset": True}, conn_id=1)
    assert slow.resets == [True]


def test_reset_does_not_require_a_new_prompt_keyword_on_stateless_models():
    class Stateless(SlowBackbone):
        def set_prompt(self, prompt, *, stream_id, busy_rows=(-1, -1)):
            assert prompt == "pick bowl"

    server = _server(Stateless(), "async")
    server.infer_for_conn({"slow_obs": torch.ones(1), "prompt": "pick bowl", "reset": True}, conn_id=1)


def test_reset_preserves_supplied_state_and_clears_missing_slot_state():
    class WithState(SlowBackbone):
        def __init__(self):
            super().__init__()
            self._init_prompt_ring(1, 1, 1, torch.device("cpu"), state_dim=1)

        def set_prompt(self, prompt, *, stream_id, busy_rows=(-1, -1), state=None, reset_episode=False):
            self.received = (state.item(), reset_episode)

    slow = WithState()
    server = _server(slow, "async")
    obs = {"slow_obs": torch.ones(1), "reset": True}
    server.infer_for_conn({**obs, "state": torch.tensor([0.5])}, conn_id=1)
    assert slow.received == (0.5, True)
    server.infer_for_conn(obs, conn_id=1)
    assert slow.received == (0.0, True)
