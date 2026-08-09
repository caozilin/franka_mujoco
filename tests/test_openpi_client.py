"""Regression checks for the locally maintained OpenPI client package."""

from __future__ import annotations

import threading

import numpy as np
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
from tasktol.geometry import canonical_rotation_vector, rotation_matrix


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
        connection.send(msgpack_numpy.packb({"model": "joint16"}))
        msgpack_numpy.unpackb(connection.recv())
        connection.send(msgpack_numpy.packb({
            "actions": np.arange(32 * 7, dtype=float).reshape(32, 7),
            "stage_target_pose": np.tile((np.pi, 0.1, 0.2), (32, 1)),
            "tolerance_frame": np.tile((np.pi, 0.3, 0.4), (32, 1)),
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
        assert result["stage_target_pose"].shape == (32, 3)
        assert result["tolerance_frame"].shape == (32, 3)
        assert result["rotation_tolerance"].shape == (32, 6)
        np.testing.assert_allclose(result["stage_target_pose"][7], (np.pi, 0.1, 0.2))
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_runner_keeps_action_and_prediction_rows_aligned() -> None:
    steps = _policy_steps({
        "actions": np.column_stack((np.arange(3), np.zeros((3, 6)))),
        "stage_target_pose": np.column_stack((np.arange(3) + 10, np.zeros((3, 2)))),
        "tolerance_frame": np.column_stack((np.arange(3) + 20, np.zeros((3, 2)))),
        "rotation_tolerance": np.column_stack((
            np.arange(3) + 30, np.arange(3) + 30,
            np.zeros((3, 4)),
        )),
    })
    for index, step in enumerate(steps):
        assert step.action[0] == index
        assert step.stage_target_rotation_vector_base_rad[0] == index + 10
        expected_frame = canonical_rotation_vector(rotation_matrix(
            np.array((index + 20.0, 0.0, 0.0)),
        ))
        np.testing.assert_allclose(
            step.tolerance_frame_rotation_vector_base_rad,
            expected_frame,
            atol=1e-12,
        )
        assert step.rotation_tolerance_rad[0] == index + 30
    legacy = _policy_steps(np.zeros((2, 7)))
    assert len(legacy) == 2 and not legacy[0].has_predicted_tolerance


if __name__ == "__main__":
    test_image_resize_and_numpy_messagepack()
    test_action_chunk_broker_and_public_imports()
    test_adapter_round_trip_over_local_websocket()
    test_adapter_preserves_aligned_task_tolerance_output()
    test_runner_keeps_action_and_prediction_rows_aligned()
    print("Bundled OpenPI client checks passed")
