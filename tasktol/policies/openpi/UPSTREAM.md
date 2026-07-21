# OpenPI client provenance

The files under `clientlib/` were copied from:

- repository: `G:/Code/openpi`
- package: `packages/openpi-client/src/openpi_client`
- revision: `981483dca0fd9acba698fea00aa6e52d56a66c58`
- license: Apache-2.0; see `UPSTREAM_LICENSE`

The only source changes made during import are package-relative imports so the
client lives under `tasktol.policies.openpi.clientlib`, plus explicit
`__init__.py` files for the runtime packages. Future upstream updates should be
copied into this directory, followed by the same import rewrite and the OpenPI
client regression test.
