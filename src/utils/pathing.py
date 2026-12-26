from pathlib import Path

PROJECT_ROOT = Path(__file__).absolute().parents[2]


def resolve_project_path(path):
    value = Path(path).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


def resolve_project_path_str(path):
    return str(resolve_project_path(path))
