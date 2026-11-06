"""Regression checks for the locally maintained OpenPI client package."""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np
import pytest
from websockets.sync.server import ServerConnection, serve

from tasktol.policies.openpi import client as adapter
from tasktol.policies.openpi.clientlib import image_tools, msgpack_numpy
from tasktol.policies.openpi.clientlib.action_chunk_broker import ActionChunkBroker
from tasktol.policies.openpi.clientlib.base_policy import BasePolicy
from tasktol.policies.openpi.clientlib.runtime.runtime import Runtime
from tasktol.policies.openpi.clientlib.websocket_client_policy import WebsocketClientPolicy
from tasktol.benchmark.runner import _policy_steps
from tasktol.data.collector import (
    OPENPI_IMAGE_HEIGHT,
    OPENPI_IMAGE_WIDTH,
    CollectionConfig,
    _openpi_video_frame,
    _task_metadata,
)


@pytest.mark.parametrize("request_timeout", [None, 1.0])
def test_websocket_heartbeat_uses_explicit_request_deadline(monkeypatch, request_timeout):
    observed = {}

    class Connection:
        def recv(self, **kwargs):
            return msgpack_numpy.packb({"model": "test"})

    def connect(*args, **kwargs):
        observed.update(kwargs)
        return Connection()

    monkeypatch.setattr("websockets.sync.client.connect", connect)
    WebsocketClientPolicy("127.0.0.1", request_timeout=request_timeout)
    if request_timeout is None:
        assert "ping_timeout" not in observed
    else:
        assert observed["ping_timeout"] is None
    assert "ping_interval" not in observed  # keepalive remains enabled


@pytest.mark.parametrize("request_timeout", [0.05, 1.0])
def test_blocking_server_warmup_respects_request_not_heartbeat_timeout(monkeypatch, request_timeout):
    from websockets.asyncio.server import serve as async_serve
    from websockets.sync.client import connect as real_connect

    ready = threading.Event()
    stop = threading.Event()
    ports = []

    async def handler(connection):
        await connection.send(msgpack_numpy.packb({"model": "blocking-warmup"}))
        await connection.recv()
        time.sleep(0.2)  # reproduce synchronous JIT blocking async ping replies
        await connection.send(msgpack_numpy.packb({"actions": np.zeros((16, 7))}))
        await connection.wait_closed()

    async def run_server():
        async with async_serve(handler, "127.0.0.1", 0, ping_interval=None) as server:
            ports.append(server.sockets[0].getsockname()[1])
            ready.set()
            await asyncio.to_thread(stop.wait)

    def fast_heartbeat(*args, **kwargs):
        kwargs["ping_interval"] = 0.02
        kwargs.setdefault("ping_timeout", 0.02)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr("websockets.sync.client.connect", fast_heartbeat)
    thread = threading.Thread(target=lambda: asyncio.run(run_server()))
    thread.start()
    policy = None
    try:
        assert ready.wait(3)
        policy = WebsocketClientPolicy(
            "127.0.0.1", ports[0], connect_timeout=1.0, request_timeout=request_timeout,
        )
        if request_timeout < 0.2:
            with pytest.raises(TimeoutError):
                policy.infer({"prompt": "test"})
        else:
            assert policy.infer({"prompt": "test"})["actions"].shape == (16, 7)
    finally:
        if policy is not None:
            policy.close()
        stop.set()
        thread.join(timeout=3)
        assert not thread.is_alive()


class _ChunkPolicy(BasePolicy):
    def __init__(self) -> None:
        self.calls = 0

    def infer(self, obs: dict) -> dict:
        self.calls += 1
        return {
            "actions": np.array(((1.0, 2.0), (3.0, 4.0))),
            "metadata": obs["metadata"],
        }


def test_image_resize_and_numpy_messagepack() -> None:
    images = np.zeros((2, 10, 20, 3), dtype=np.uint8)
    resized = image_tools.resize_with_pad(images, 16, 16)
    assert resized.shape == (2, 16, 16, 3)

    source = {
        "float": np.array((1.0, np.nan), dtype=np.float32),
        "integer": np.array(((1, 2), (3, 4)), dtype=np.int16),
        "scalar": np.bool_(True),
    }
    restored = msgpack_numpy.unpackb(msgpack_numpy.packb(source))
    assert restored["float"].dtype == source["float"].dtype
    assert np.array_equal(restored["float"], source["float"], equal_nan=True)
    assert np.array_equal(restored["integer"], source["integer"])
    assert restored["scalar"] == source["scalar"]


def test_collector_records_exact_openpi_letterboxed_frames() -> None:
    source = np.full((480, 640, 3), (17, 83, 201), dtype=np.uint8)
    frame = _openpi_video_frame(source)

    assert frame.shape == (OPENPI_IMAGE_HEIGHT, OPENPI_IMAGE_WIDTH, 3)
    assert frame.dtype == np.uint8
    assert frame.flags.c_contiguous
    np.testing.assert_array_equal(frame[:28], 0)
    assert np.all(frame[28:196] == np.asarray((17, 83, 201), dtype=np.uint8))
    np.testing.assert_array_equal(frame[196:], 0)

    metadata = _task_metadata(CollectionConfig(), "instructions.json")
    assert metadata["video"]["resolution"] == [224, 224]
    assert metadata["video"]["source_render_resolution"] == [640, 480]
    assert metadata["video"]["preprocessing"]["name"] == "openpi_resize_with_pad"


def test_action_chunk_broker_and_public_imports() -> None:
    policy = _ChunkPolicy()
    broker = ActionChunkBroker(policy, action_horizon=2)
    first = broker.infer({"metadata": "kept"})
    second = broker.infer({"metadata": "ignored until next chunk"})
    assert np.array_equal(first["actions"], (1.0, 2.0))
    assert np.array_equal(second["actions"], (3.0, 4.0))
    assert first["metadata"] == second["metadata"] == "kept"
    assert policy.calls == 1
    assert Runtime is not None
    assert WebsocketClientPolicy is not None

    observation = adapter.franka_mujoco_observation(
        np.array((0.4, 0.0, 0.5)), np.array((np.pi, 0.0, 0.0)),
        np.array((0.03, 0.04)),
        np.zeros((8, 8, 3)), np.zeros((8, 8, 3)), "pick"
    )
    np.testing.assert_allclose(
        observation["observation/state"],
        (0.4, 0.0, 0.5, np.pi, 0.0, 0.0, 0.035),
    )


def test_adapter_round_trip_over_local_websocket() -> None:
    def handler(connection: ServerConnection) -> None:
        connection.send(msgpack_numpy.packb({"model": "local-test"}))
        request = msgpack_numpy.unpackb(connection.recv())
        assert request["prompt"] == "pick"
        connection.send(msgpack_numpy.packb({"actions": np.zeros((2, 7))}))

    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        port = server.socket.getsockname()[1]
        policy = adapter.OpenPIWebsocketPolicy(
            adapter.OpenPIClientConfig(host="127.0.0.1", port=port)
        )
        assert policy.server_metadata == {"model": "local-test"}
        result = policy.infer({"prompt": "pick"})
        assert result["actions"].shape == (2, 7)
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_adapter_preserves_aligned_task_tolerance_output() -> None:
    def handler(connection: ServerConnection) -> None:
        connection.send(msgpack_numpy.packb({"model": "tasktol-7-plus-6"}))
        msgpack_numpy.unpackb(connection.recv())
        connection.send(msgpack_numpy.packb({
            "actions": np.arange(32 * 7, dtype=float).reshape(32, 7),
            "rotation_tolerance": np.tile((0.0, 0.0, 0.5, 0.5, 0.0, 0.0), (32, 1)),
        }))

    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        policy = adapter.OpenPIWebsocketPolicy(adapter.OpenPIClientConfig(
            host="127.0.0.1", port=server.socket.getsockname()[1],
        ))
        result = policy.infer({"prompt": "pick"})
        assert result["actions"].shape == (32, 7)
        assert "tolerance_frame_code" not in result
        assert "tolerance_frame" not in result
        assert result["rotation_tolerance"].shape == (32, 6)
        np.testing.assert_allclose(
            result["rotation_tolerance"][7], (0.0, 0.0, 0.5, 0.5, 0.0, 0.0),
        )
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_runner_keeps_action_and_prediction_rows_aligned() -> None:
    steps = _policy_steps({
        "actions": np.column_stack((np.arange(3), np.zeros((3, 6)))),
        "rotation_tolerance": np.column_stack((
            np.arange(3) + 30, np.arange(3) + 30,
            np.zeros((3, 4)),
        )),
    })
    for index, step in enumerate(steps):
        assert step.action[0] == index
        assert step.has_predicted_tolerance
        assert step.rotation_tolerance_rad[0] == index + 30
    legacy = _policy_steps(np.zeros((2, 7)))
    assert len(legacy) == 2 and not legacy[0].has_predicted_tolerance


def _adapter_for_output(output: dict) -> adapter.OpenPIWebsocketPolicy:
    class Client:
        def infer(self, observation: dict) -> dict:
            return output

    policy = object.__new__(adapter.OpenPIWebsocketPolicy)
    policy.config = adapter.OpenPIClientConfig()
    policy._client = Client()
    return policy


@pytest.mark.parametrize("key, columns", [
    ("stage_target_pose", 6), ("tolerance_frame_code", 2), ("tolerance_frame", 3),
])
def test_policy_boundaries_reject_obsolete_predictions(key: str, columns: int) -> None:
    output = {
        "actions": np.zeros((1, 7)),
        key: np.zeros((1, columns)),
        "rotation_tolerance": np.zeros((1, 6)),
    }
    with pytest.raises(KeyError, match=f"obsolete '{key}'"):
        _policy_steps(output)
    with pytest.raises(KeyError, match=f"obsolete '{key}'"):
        _adapter_for_output(output).infer({})


@pytest.mark.parametrize("output", [
    {"actions": np.zeros((0, 7))},
    {"actions": np.zeros((2, 15))},
    {"actions": np.zeros((2, 13))},
    {"actions": np.full((1, 7), np.nan)},
    {"actions": np.zeros((2, 7)), "rotation_tolerance": np.zeros((1, 6))},
    {"actions": np.zeros((2, 7)), "rotation_tolerance": np.zeros((2, 2))},
    {"actions": np.zeros((2, 7)), "rotation_tolerance": np.full((2, 6), np.inf)},
])
def test_policy_boundaries_reject_malformed_chunks(output: dict) -> None:
    with pytest.raises(ValueError):
        _policy_steps(output)
    with pytest.raises(ValueError):
        _adapter_for_output(output).infer({})


def test_single_step_7_plus_6_output() -> None:
    output = {"actions": np.zeros(7), "rotation_tolerance": np.arange(6) * 0.1}
    result = _adapter_for_output(output).infer({})
    steps = _policy_steps(result)
    assert len(steps) == 1
    np.testing.assert_allclose(steps[0].rotation_tolerance_rad, output["rotation_tolerance"])


if __name__ == "__main__":
    test_image_resize_and_numpy_messagepack()
    test_action_chunk_broker_and_public_imports()
    test_adapter_round_trip_over_local_websocket()
    test_adapter_preserves_aligned_task_tolerance_output()
    test_runner_keeps_action_and_prediction_rows_aligned()
    print("Bundled OpenPI client checks passed")
