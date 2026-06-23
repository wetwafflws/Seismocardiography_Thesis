"""
Workspace path configuration for standalone SCG apps.
On first launch, prompts user to select project root directory.
Saves path to ~/.scg_apps/config.json for subsequent launches.
"""
import json
import os
import sys
from pathlib import Path

CONFIG_DIR = Path.home() / ".scg_apps"
CONFIG_FILE = CONFIG_DIR / "config.json"

_workspace_root = None


def initialize():
    """Ensure config is loaded; prompt on first launch if needed.

    Must be called AFTER QApplication is created (since it may show a dialog).
    Sets the internal workspace root for subsequent resolve_path() calls.
    """
    global _workspace_root
    config = _load_config()
    workspace = config.get("workspace_root")

    if workspace and os.path.isdir(workspace):
        _workspace_root = workspace
        return

    # First launch — prompt user to select the project root
    _workspace_root = _prompt_and_save()


def get_workspace_root():
    """Return the configured workspace root (absolute path)."""
    if _workspace_root is None:
        initialize()
    return _workspace_root


def resolve_path(relative_path):
    """Resolve a relative path against the configured workspace root.

    If relative_path is already absolute, returns it unchanged.
    """
    if os.path.isabs(relative_path):
        return relative_path
    root = get_workspace_root()
    return os.path.join(root, relative_path)


def _load_config():
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def _save_config(config):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)


def _prompt_and_save():
    """Show a QFileDialog to select the workspace root."""
    from PyQt5.QtWidgets import QApplication, QFileDialog

    # Ensure QApplication exists (it should, since initialize() is called after creation)
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    # Suggest a sensible default
    if getattr(sys, "frozen", False):
        # Running as PyInstaller bundle — start from the bundle's location
        default_dir = os.path.dirname(sys.executable)
    else:
        default_dir = os.getcwd()

    workspace = QFileDialog.getExistingDirectory(
        None,
        "Select Project Workspace Root\n(where Data/, SUBJECT_Data/, Saved_Peaks/, etc. are located)",
        default_dir,
    )

    if not workspace:
        # User cancelled — fall back to current directory
        workspace = os.getcwd()

    _save_config({"workspace_root": workspace})
    return workspace
