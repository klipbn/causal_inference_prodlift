# Third-party notices

The distribution bundles no third-party source code or datasets. Runtime dependencies retain their own licenses.

## Runtime and optional components

The MIT license covers the project's implementation. The installed dependency
licenses and method references are recorded in the [security review](docs/evidence/security.md).
Keep upstream notices and check redistribution terms if shipping a combined
environment. In particular, the optional Bayesian environment includes LGPL
code in a separately installed dependency.

## Data sources

[The manifest](src/prodlift/data/sources.json) pins URLs and SHA-256 digests.
The following labels describe the source projects. They do not grant rights
to redistribute the underlying observations. Verify terms with the original
provider before reuse. No dataset is part of the distribution.

| Dataset | Source | Source license or limitation |
| --- | --- | --- |
| mpdta | csdid | MIT |
| prop99 | synthdid | BSD-3-Clause |
| basque | pysyncon | MIT |
| senate | rdrobust | GPL source, only observations used |
| ehec | Advanced-DID | No license specified |
| castle, close_college, nsw_mixtape, cps_mixtape, nhefs_complete | causaldata | MIT declared on PyPI only |
| sipp1991 | DMLonGitHub | Custom terms, review before use |
| darfur | PySensemakr | MIT |
