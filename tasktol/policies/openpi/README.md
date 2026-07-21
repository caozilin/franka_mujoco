# OpenPI client

`clientlib/` is a locally maintained copy of the complete runtime source from
`G:/Code/openpi/packages/openpi-client`. It includes websocket transport,
NumPy MessagePack serialization, image preprocessing, action-chunk handling,
and the generic agent/environment runtime.

`client.py` maps this project's observations and validates the returned action
chunks. The project no longer imports an externally installed `openpi_client`
package. See `UPSTREAM.md` for provenance and update instructions.
