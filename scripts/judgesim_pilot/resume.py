"""Save and restore the training state at completed optimizer boundaries."""
import json
from pathlib import Path
import random
import shutil
import tempfile
from zipfile import ZipFile

import torch


def write_checkpoint(directory, model, optimizer, scheduler, history, identity, digest):
    step = history[-1]["step"]
    destination = directory / f"checkpoint-{step:04d}.zip"
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        adapter = scratch / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        (scratch / "pilot_run.json").write_text(
            json.dumps({"config": identity["config"], "steps": history}, indent=2) + "\n",
            encoding="utf-8",
        )
        (scratch / "manifest.json").write_text(
            json.dumps({"step": step, **identity}, indent=2) + "\n", encoding="utf-8"
        )
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
            },
            scratch / "training_state.pt",
        )
        archive = scratch / "checkpoint.zip"
        with ZipFile(archive, "w") as package:
            for file in sorted(scratch.rglob("*")):
                if file.is_file() and file != archive:
                    package.write(file, file.relative_to(scratch).as_posix())
        partial = destination.with_suffix(".zip.part")
        shutil.copyfile(archive, partial)
        if digest(partial) != digest(archive):
            raise IOError(f"Checkpoint copy failed verification: {partial}")
        if destination.exists():
            raise FileExistsError(destination)
        partial.replace(destination)
        if digest(destination) != digest(archive):
            raise IOError(f"Published checkpoint failed verification: {destination}")
        log_partial = directory / "pilot_run.json.part"
        shutil.copyfile(scratch / "pilot_run.json", log_partial)
        log_partial.replace(directory / "pilot_run.json")
    return destination


def unpack_checkpoint(archive, scratch):
    with ZipFile(archive) as package:
        required = {
            "adapter/adapter_model.safetensors", "adapter/adapter_config.json",
            "manifest.json", "pilot_run.json", "training_state.pt",
        }
        if not required <= set(package.namelist()):
            raise ValueError(f"Incomplete checkpoint: {archive}")
        for entry in package.infolist():
            if not (scratch / entry.filename).resolve().is_relative_to(scratch.resolve()):
                raise ValueError(f"Invalid checkpoint path: {entry.filename}")
        package.extractall(scratch)
    manifest = json.loads((scratch / "manifest.json").read_text(encoding="utf-8"))
    history = json.loads((scratch / "pilot_run.json").read_text(encoding="utf-8"))["steps"]
    if archive.name != f"checkpoint-{manifest['step']:04d}.zip":
        raise ValueError("Checkpoint filename and completed step disagree")
    return manifest, history


def restore_state(path, optimizer, scheduler):
    state = torch.load(path, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
