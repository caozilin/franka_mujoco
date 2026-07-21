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

    observation = adapter.libero_style_observation(
        np.zeros(7), 0.04, np.zeros((8, 8, 3)), np.zeros((8, 8, 3)), "pick"
    )
    assert observation["observation/state"].shape == (8,)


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
        actions = policy.infer({"prompt": "pick"})
        assert actions.shape == (2, 7)
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


if __name__ == "__main__":
    test_image_resize_and_numpy_messagepack()
    test_action_chunk_broker_and_public_imports()
    test_adapter_round_trip_over_local_websocket()
    print("Bundled OpenPI client checks passed")
