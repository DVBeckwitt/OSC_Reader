# Security Policy

## Supported Versions

`OSC_Reader` is a local desktop package and scientific toolkit. Security fixes
are considered for the current `main` branch and the latest published internal
package build, if one exists.

## Reporting a Vulnerability

Do not open a public issue for suspected vulnerabilities, leaked credentials,
or private detector data exposure. Use GitHub private vulnerability reporting if
it is enabled for the repository. If private reporting is unavailable, contact
the maintainer listed in `setup.py` and include:

- affected version or commit,
- operating system and Python version,
- minimal reproduction steps,
- whether any credential, private dataset, or local file path was exposed.

The project has no hosted service, database, or production environment. Most
security issues are expected to involve local file handling, dependency risk,
packaging, CI configuration, or accidental data disclosure.

## Local Secret Hygiene

Never commit `.env` files, private keys, API tokens, raw detector datasets,
cache files, or generated archives. The CI workflow includes a focused scan for
common high-risk secret patterns and reports only affected paths instead of
matched values, but contributors remain responsible for reviewing their diffs
before opening a pull request.
