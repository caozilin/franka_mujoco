# OpenPI client boundary

This package deliberately mirrors the small client side of
`G:/Code/openpi/packages/openpi-client`: websocket transport stays in the
official `openpi_client` package, while this project owns observation mapping,
action validation, TaskTol processing, and benchmark integration.

The dependency is optional and lazily imported. Installing/copying the OpenPI
client does not affect MuJoCo data collection or scripted-policy benchmarks.
