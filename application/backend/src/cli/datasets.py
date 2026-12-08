"""Dataset management CLI commands."""

import asyncio
import sys
from pathlib import Path
from uuid import UUID

import click


@click.group()
def datasets() -> None:
    """Import LeRobot v3 datasets from local folders.

    For Hugging Face repositories, use hf dataset instead. Local-folder imports
    require an environment association; Hub imports create a temporary empty one.
    """


@datasets.command("import-dir")
@click.option(
    "--source-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Existing LeRobot v3 dataset directory containing meta/ and data/.",
)
@click.option("--project-id", required=True, type=click.UUID, help="Existing target Studio project UUID.")
@click.option(
    "--environment-id", required=True, type=click.UUID, help="Existing environment UUID in the target project."
)
@click.option("--dataset-name", required=True, type=str, help="Display name for the imported dataset.")
@click.option(
    "--default-task", type=str, default="", show_default=True, help="Default task description stored in Studio."
)
@click.option("--move/--copy", default=False, show_default=True, help="Move removes the source; copy keeps it intact.")
def import_dir(
    source_dir: Path,
    project_id: UUID,
    environment_id: UUID,
    dataset_name: str,
    default_task: str,
    move: bool,
) -> None:
    """Import a LeRobot v3 dataset directly from a local folder (copy or move).

    Unlike the UI's ZIP-upload import flow, this reads the dataset straight off disk,
    so it's suited for large local datasets already staged on the backend host.

    Requires an existing project and environment. Copies files by default;
    --move removes the source directory on success. Unlike hf dataset import,
    this command has no --dry-run, --json, or resumable-transfer interface.

    \b
    Example (replace the UUID placeholders):
      physicalai-studio datasets import-dir --source-dir ./dataset \\
        --project-id PROJECT_UUID --environment-id ENVIRONMENT_UUID --dataset-name "My data"
    """
    from db import get_async_db_session_ctx
    from schemas import Dataset
    from services.dataset_import_dir_service import DatasetImportDirService
    from services.dataset_service import DatasetService

    click.echo(f"Importing dataset from folder: {source_dir}")
    click.echo(f"Mode: {'move' if move else 'copy'}")

    async def _run_import() -> None:
        async def persist_dataset(dataset: Dataset) -> Dataset:
            async with get_async_db_session_ctx() as session:
                return await DatasetService(session).create_dataset(dataset)

        service = DatasetImportDirService(persist_dataset=persist_dataset)
        dataset = await service.import_dataset_directory(
            source_dir=source_dir,
            project_id=project_id,
            environment_id=environment_id,
            dataset_name=dataset_name,
            default_task=default_task,
            move=move,
        )
        click.echo("Dataset imported successfully!")
        click.echo(f"Dataset ID: {dataset.id}")
        click.echo(f"Dataset path: {dataset.path}")

    try:
        asyncio.run(_run_import())
    except Exception as e:
        click.echo(f"Dataset import failed: {e}")
        sys.exit(1)


def _size(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size_bytes} B"


@datasets.command("classify-recordings")
@click.option("--project-id", required=True, type=click.UUID, help="The Studio project whose datasets to classify.")
@click.option("--apply", "apply_", is_flag=True, help="Write the plan's change for the ids in --ids (else: plan only).")
@click.option("--ids", default="", help="Comma-separated dataset ids, checked against the plan; required with --apply.")
def classify_recordings(project_id: UUID, apply_: bool, ids: str) -> None:
    """Mark old evaluation datasets as evaluation recordings, by database facts.

    Without --apply, prints the plan: for every dataset of the project, the rule
    it falls under, the facts behind it, its episodes and size. Nothing changes.

    \b
    Rules, first match wins:
      1  recorded into by one evaluation      -> evaluation, owned by it
      2  Studio's Start name, used by nothing -> evaluation, unlinked
      3  empty, used only by models           -> model_link
      4  anything else                        -> stays as it is

    With --apply, only the ids passed are written, all or nothing; an id the
    plan does not have, or one under rule 4, refuses the whole run. Nothing is
    deleted. A rerun changes nothing.

    \b
    Example:
      physicalai-studio datasets classify-recordings --project-id PROJECT_UUID
      physicalai-studio datasets classify-recordings --project-id PROJECT_UUID --apply --ids ID1,ID2
    """
    from db import get_async_db_session_ctx
    from services import recording_classification

    chosen = [part.strip() for part in ids.split(",") if part.strip()]
    if chosen and not apply_:
        click.echo("--ids is used only with --apply; showing the plan.")

    async def _run() -> list[recording_classification.Classification]:
        async with get_async_db_session_ctx() as session:
            if apply_:
                return await recording_classification.apply(session, project_id, chosen)
            return await recording_classification.plan(session, project_id)

    try:
        found = asyncio.run(_run())
    except recording_classification.ClassificationRefusedError as refused:
        click.echo(str(refused), err=True)
        sys.exit(2)

    for item in found:
        change = f"{item.kind} -> {item.target}" if item.changes else f"{item.kind} (no change)"
        owner = f" owner={item.origin['evaluation_id']}" if item.origin else ""
        note = f" [{item.note}]" if item.note else ""
        click.echo(
            f"{item.dataset_id}  rule {item.rule}  {change}{owner}  episodes={item.episodes}  "
            f"size={_size(item.size_bytes)}  {item.facts()}  {item.name!r}{note}"
        )
    if apply_:
        click.echo(f"Applied to {len(found)} dataset(s); nothing was deleted.")
    else:
        click.echo("Plan only: nothing was written. Re-run with --apply --ids ID,... for the ids you verified.")
