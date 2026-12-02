from pathlib import Path

from .slurm import SlurmJobPackage, SlurmJobRequest, prepare_slurm_job

SCENE_COMMANDS = {
    "scene-extract",
    "scene-group",
    "scene-review-export",
    "scene-review-apply",
}


def prepare_scene_slurm_job(
    request: SlurmJobRequest, package_dir: Path
) -> SlurmJobPackage:
    environment = request.python_environment
    if environment is None:
        raise ValueError("scene jobs require the shared Python environment")

    python = str(Path(environment.venv) / "bin/python")
    if request.argv[:3] != (python, "-m", "preprocessing.cli"):
        raise ValueError("scene argv must start with the shared Python CLI")
    if len(request.argv) < 4 or request.argv[3] not in SCENE_COMMANDS:
        raise ValueError("scene argv must select a supported scene command")

    devices = []
    for index, argument in enumerate(request.argv[4:], start=4):
        if argument == "--":
            break
        option, equals, value = argument.partition("=")
        if option.startswith("--d") and "--device".startswith(option):
            if equals:
                devices.append(value)
            elif index + 1 < len(request.argv):
                devices.append(request.argv[index + 1])

    device = devices[-1] if devices else "cpu"
    if (
        request.argv[3] == "scene-extract"
        and (device == "cuda" or device.startswith("cuda:"))
        and request.resources.gpu_count is None
    ):
        raise ValueError("CUDA scene extraction requires an explicit Slurm GPU request")

    return prepare_slurm_job(request, package_dir)
