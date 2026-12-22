"""Command line interface for NEMAR downloads and ``python -m nemar`` entry point."""

from pathlib import Path
from typing import Annotated

import typer

import nemar
from nemar._constants import DEFAULT_DATA_URL
from nemar._download import download, fetch_dataset_index

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


@app.command(name="download")
def download_cli(
    dataset: Annotated[
        str,
        typer.Argument(
            metavar="DATASET",
            help="The NEMAR dataset identifier, for example nm000132.",
        ),
    ],
    tag: Annotated[
        str | None,
        typer.Option(
            "--tag",
            "-t",
            help="The NEMAR dataset version, for example v1.1.1 or latest.",
            show_default=False,
        ),
    ] = None,
    target_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            "--target-dir",
            help=(
                "The directory to download to. Defaults to the dataset id "
                "under the current working directory."
            ),
            show_default=False,
        ),
    ] = None,
    include: Annotated[
        list[str] | None,
        typer.Option(
            "--include",
            "-i",
            help="Only include matching files or directories. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude",
            "-x",
            help="Exclude matching files or directories. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    subject: Annotated[
        list[str] | None,
        typer.Option(
            "--subject",
            help="BIDS subject label. Accepts 001 or sub-001. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    session: Annotated[
        list[str] | None,
        typer.Option(
            "--session",
            help="BIDS session label. Accepts 01 or ses-01. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    task: Annotated[
        list[str] | None,
        typer.Option(
            "--task",
            help="BIDS task label. Accepts MMN or task-MMN. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    run: Annotated[
        list[str] | None,
        typer.Option(
            "--run",
            help="BIDS run label. Accepts 01 or run-01. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    acquisition: Annotated[
        list[str] | None,
        typer.Option(
            "--acquisition",
            "--acq",
            help="BIDS acquisition label. Accepts high or acq-high. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    datatype: Annotated[
        list[str] | None,
        typer.Option(
            "--datatype",
            help="BIDS datatype directory, for example eeg or anat. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    suffix: Annotated[
        list[str] | None,
        typer.Option(
            "--suffix",
            help="BIDS suffix, for example eeg, events, or T1w. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    extension: Annotated[
        list[str] | None,
        typer.Option(
            "--extension",
            "--ext",
            help="File extension, for example .set, .fdt, or .tsv. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    scope: Annotated[
        list[str] | None,
        typer.Option(
            "--scope",
            help=(
                "Dataset scope: raw, derivatives, stimuli, sourcedata, or code. "
                "Can be repeated."
            ),
            show_default=False,
        ),
    ] = None,
    pipeline: Annotated[
        list[str] | None,
        typer.Option(
            "--pipeline",
            help="Derivative pipeline under derivatives/<pipeline>/. Can be repeated.",
            show_default=False,
        ),
    ] = None,
    entity: Annotated[
        list[str] | None,
        typer.Option(
            "--entity",
            help='Generic BIDS entity filter as "key=value". Can be repeated.',
            show_default=False,
        ),
    ] = None,
    downloader: Annotated[
        str,
        typer.Option(
            "--downloader",
            help=(
                "Transfer backend: auto, python, datalad, or s3. "
                "auto composes S3 → DataLad (when advertised) → HTTPS. "
                "python opts out of every layer and uses HTTPS only. "
                "s3 fetches from the public NEMAR S3 bucket with no fallback. "
                "datalad layers DataLad over HTTPS when a datalad_url is "
                "advertised. Private datasets always use Git and Python HTTPS."
            ),
        ),
    ] = "auto",
    verify_hash: Annotated[
        bool,
        typer.Option(help="Verify checksums when the NEMAR manifest provides them."),
    ] = True,
    verify_size: Annotated[
        bool,
        typer.Option(help="Verify downloaded file sizes when known."),
    ] = True,
    max_retries: Annotated[
        int,
        typer.Option(help="Retry count for metadata and file downloads."),
    ] = 5,
    max_concurrent_downloads: Annotated[
        int,
        typer.Option(
            "--jobs",
            "-j",
            "--max-concurrent-downloads",
            min=1,
            help="Maximum parallel downloads.",
        ),
    ] = 16,
    metadata_timeout: Annotated[
        float,
        typer.Option(
            "--metadata-timeout",
            min=0.0,
            help=(
                "Timeout (seconds) for the small metadata fetches "
                "(index, version, manifest)."
            ),
        ),
    ] = 30.0,
    stimuli: Annotated[
        bool,
        typer.Option(
            "--stimuli",
            help=("Include the ``stimuli`` scope alongside the default ``raw`` scope."),
        ),
    ] = False,
    derivatives: Annotated[
        bool,
        typer.Option(
            "--derivatives",
            help=(
                "Include the ``derivatives`` scope alongside the default ``raw`` scope."
            ),
        ),
    ] = False,
    sourcedata: Annotated[
        bool,
        typer.Option(
            "--sourcedata",
            help=(
                "Include the ``sourcedata`` scope alongside the default "
                "``raw`` scope. ``sourcedata/`` holds the original "
                "pre-BIDS distribution as published upstream."
            ),
        ),
    ] = False,
    no_data: Annotated[
        bool,
        typer.Option(
            "--no-data",
            help=(
                "Skip annexed binaries. Only fetch git-tracked sidecars "
                "(JSON, TSV, README, etc.); useful for inspection."
            ),
        ),
    ] = False,
    trust_existing: Annotated[
        bool,
        typer.Option(
            "--trust-existing",
            help=(
                "Faster idempotent re-runs: trust files already on disk "
                "with the right size and skip re-hashing them. Freshly "
                "downloaded files are still hash-verified."
            ),
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Print the resolved download parameters before starting.",
        ),
    ] = False,
    data_url: Annotated[
        str,
        typer.Option(
            "--data-url",
            help="NEMAR data origin. Must stay on data.nemar.org by default.",
        ),
    ] = DEFAULT_DATA_URL,
) -> None:
    """Download public or authenticated NEMAR datasets."""
    resolved_scope = scope
    if not resolved_scope and (stimuli or derivatives or sourcedata):
        resolved_scope = [
            "raw",
            *(["stimuli"] if stimuli else []),
            *(["derivatives"] if derivatives else []),
            *(["sourcedata"] if sourcedata else []),
        ]
    if verbose:
        typer.secho("nemar-py download parameters:", err=True, bold=True)
        for label, val in (
            ("dataset", dataset),
            ("tag", tag or "latest"),
            ("target_dir", target_dir or dataset),
            ("scope", resolved_scope or "[raw]"),
            ("subject", subject),
            ("task", task),
            ("include", include),
            ("exclude", exclude),
            ("downloader", downloader),
            ("jobs", max_concurrent_downloads),
            ("metadata_timeout", f"{metadata_timeout}s"),
            ("no_data", no_data),
            ("data_url", data_url),
        ):
            typer.secho(f"  {label:<17} = {val}", err=True)
    try:
        download(
            dataset=dataset,
            tag=tag,
            target_dir=target_dir,
            include=include,
            exclude=exclude,
            subject=subject,
            session=session,
            task=task,
            run=run,
            acquisition=acquisition,
            datatype=datatype,
            suffix=suffix,
            extension=extension,
            scope=resolved_scope,
            pipeline=pipeline,
            entity=entity,
            downloader=downloader,
            verify_hash=verify_hash,
            verify_size=verify_size,
            max_retries=max_retries,
            max_concurrent_downloads=max_concurrent_downloads,
            metadata_timeout=metadata_timeout,
            no_data=no_data,
            trust_existing=trust_existing,
            data_url=data_url,
        )
    except (RuntimeError, ValueError, FileExistsError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc


@app.command(name="versions")
def versions_cli(
    dataset: Annotated[
        str,
        typer.Argument(
            metavar="DATASET",
            help="The NEMAR dataset identifier, for example nm000132.",
        ),
    ],
    data_url: Annotated[
        str,
        typer.Option(
            "--data-url",
            help="NEMAR data origin. Must stay on data.nemar.org by default.",
        ),
    ] = DEFAULT_DATA_URL,
    max_retries: Annotated[
        int,
        typer.Option(help="Retry count for the dataset index request."),
    ] = 5,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print the raw dataset index as JSON."),
    ] = False,
) -> None:
    """Show versions advertised by the public NEMAR data endpoint."""
    try:
        index = fetch_dataset_index(
            dataset=dataset,
            data_url=data_url,
            max_retries=max_retries,
        )
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc

    if json_output:
        typer.echo(index.model_dump_json(indent=2))
        return

    typer.echo(f"{index.dataset_id} latest: {index.latest}")
    typer.echo("version\tcreated_at\tdoi\tmanifest_url")
    for version in index.versions:
        label = version.version
        if version.version == index.latest:
            label += " (latest)"
        typer.echo(
            "\t".join(
                [
                    label,
                    version.created_at or "",
                    version.doi or "",
                    version.manifest_url,
                ]
            )
        )


def show_version_callback(show_version: bool) -> None:
    """Print package version and exit."""
    if show_version:
        typer.echo(f"This is nemar-py {nemar.__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            help="Show the version of nemar-py.",
            callback=show_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Access NEMAR datasets."""


if __name__ == "__main__":
    app()
