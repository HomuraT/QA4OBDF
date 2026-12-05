"""Thin wrappers around Ontop CLI commands.

Requires the ``ontop`` executable to be available. Resolution order for
the binary path: explicit argument > ``ONTOP_CLI_PATH`` env var > ``ontop``
on ``PATH``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from loguru import logger


def _resolve_ontop_cli(ontop_cli: str | None = None) -> str:
    if ontop_cli:
        return ontop_cli
    env = os.environ.get("ONTOP_CLI_PATH")
    if env:
        return env
    found = shutil.which("ontop")
    if found:
        return found
    raise FileNotFoundError(
        "Ontop CLI not found. Provide ontop_cli, set ONTOP_CLI_PATH, "
        "or ensure 'ontop' is on PATH."
    )


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    logger.debug(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Ontop command failed (exit {result.returncode}):\n"
            f"  cmd: {' '.join(cmd)}\n"
            f"  stderr: {result.stderr.strip()}"
        )
    if result.stderr.strip():
        logger.debug(f"Ontop stderr: {result.stderr.strip()}")
    return result


def extract_db_metadata(
    properties_path: str | Path,
    output_path: str | Path,
    *,
    ontop_cli: str | None = None,
) -> Path:
    """Run ``ontop extract-db-metadata -p <props> -o <output>``."""
    cli = _resolve_ontop_cli(ontop_cli)
    properties_path = Path(properties_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run([cli, "extract-db-metadata", "-p", str(properties_path), "-o", str(output_path)])
    logger.info(f"DB metadata extracted → {output_path}")
    return output_path


def obda_to_r2rml(
    input_obda: str | Path,
    output_ttl: str | Path,
    *,
    properties_path: str | Path | None = None,
    ontology_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    ontop_cli: str | None = None,
) -> Path:
    """Run ``ontop mapping to-r2rml`` to convert OBDA → R2RML TTL."""
    cli = _resolve_ontop_cli(ontop_cli)
    input_obda = Path(input_obda).resolve()
    output_ttl = Path(output_ttl).resolve()
    output_ttl.parent.mkdir(parents=True, exist_ok=True)

    cmd = [cli, "mapping", "to-r2rml", "-i", str(input_obda), "-o", str(output_ttl)]
    if properties_path:
        cmd.extend(["-p", str(Path(properties_path).resolve())])
    if ontology_path:
        cmd.extend(["-t", str(Path(ontology_path).resolve())])
    if metadata_path:
        cmd.extend(["-d", str(Path(metadata_path).resolve())])

    try:
        _run(cmd)
    except RuntimeError as exc:
        message = str(exc)
        if metadata_path and "Has no parent provider. Should not have been called" in message:
            logger.warning(
                "Ontop failed to normalize a black-box view with offline metadata; "
                "retrying OBDA → R2RML without the metadata file."
            )
            retry_cmd = cmd[:]
            metadata_flag_index = retry_cmd.index("-d")
            del retry_cmd[metadata_flag_index:metadata_flag_index + 2]
            _run(retry_cmd)
        else:
            raise
    logger.info(f"OBDA → R2RML converted → {output_ttl}")
    return output_ttl


def r2rml_to_obda(
    input_ttl: str | Path,
    output_obda: str | Path,
    *,
    ontop_cli: str | None = None,
) -> Path:
    """Run ``ontop mapping to-obda -i <ttl> -o <obda>`` to convert R2RML TTL → OBDA."""
    cli = _resolve_ontop_cli(ontop_cli)
    input_ttl = Path(input_ttl).resolve()
    output_obda = Path(output_obda).resolve()
    output_obda.parent.mkdir(parents=True, exist_ok=True)
    _run([cli, "mapping", "to-obda", "-i", str(input_ttl), "-o", str(output_obda)])
    logger.info(f"R2RML TTL → OBDA converted → {output_obda}")
    return output_obda


def bootstrap(
    base_iri: str,
    mapping_path: str | Path,
    ontology_path: str | Path,
    *,
    properties_path: str | Path | None = None,
    ontop_cli: str | None = None,
) -> None:
    """Run ``ontop bootstrap`` to generate default OBDA + OWL from a database."""
    cli = _resolve_ontop_cli(ontop_cli)
    cmd = [
        cli, "bootstrap",
        "-b", base_iri,
        "-m", str(Path(mapping_path).resolve()),
        "-t", str(Path(ontology_path).resolve()),
    ]
    if properties_path:
        cmd.extend(["-p", str(Path(properties_path).resolve())])
    _run(cmd)
    logger.info(f"Bootstrap complete → {mapping_path}, {ontology_path}")
