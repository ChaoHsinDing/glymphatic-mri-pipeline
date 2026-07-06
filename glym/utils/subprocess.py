"""Subprocess utilities for running shell commands."""

import subprocess
from pathlib import Path
from typing import Optional, List, Union

from .logging import get_logger


class CommandError(Exception):
    """Raised when a shell command fails."""

    def __init__(self, cmd: str, returncode: int, stderr: str):
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"Command failed (exit {returncode}): {cmd}\n{stderr}")


def run_command(
    cmd: Union[str, List[str]],
    cwd: Optional[Path] = None,
    env: Optional[dict] = None,
    check: bool = True,
    capture_output: bool = True,
    log_output: bool = True
) -> subprocess.CompletedProcess:
    """Run a shell command with logging and error handling.

    Args:
        cmd: Command to run (string or list of arguments).
        cwd: Working directory for the command.
        env: Environment variables (added to current environment).
        check: If True, raise CommandError on non-zero exit.
        capture_output: If True, capture stdout and stderr.
        log_output: If True, log the command and output.

    Returns:
        CompletedProcess instance.

    Raises:
        CommandError: If command fails and check=True.
    """
    import os

    logger = get_logger()

    # Convert list to string for logging
    cmd_str = cmd if isinstance(cmd, str) else " ".join(cmd)

    if log_output:
        logger.info(f"Running: {cmd_str}")

    # Merge environment
    full_env = os.environ.copy()
    if env:
        full_env.update(env)

    # Run command
    result = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        cwd=cwd,
        env=full_env,
        capture_output=capture_output,
        text=True
    )

    # Log output
    if log_output and capture_output:
        if result.stdout:
            for line in result.stdout.strip().split("\n"):
                logger.debug(f"  {line}")
        if result.stderr:
            for line in result.stderr.strip().split("\n"):
                logger.debug(f"  [stderr] {line}")

    # Check for errors
    if check and result.returncode != 0:
        stderr = result.stderr if capture_output else ""
        raise CommandError(cmd_str, result.returncode, stderr)

    return result


def check_command_exists(cmd: str) -> bool:
    """Check if a command exists in PATH.

    Args:
        cmd: Command name to check.

    Returns:
        True if command exists, False otherwise.
    """
    try:
        result = subprocess.run(
            ["which", cmd],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return result.returncode == 0
    except Exception:
        return False


def get_command_version(cmd: str, version_flag: str = "--version") -> Optional[str]:
    """Get the version string of a command.

    Args:
        cmd: Command name.
        version_flag: Flag to get version (default: --version).

    Returns:
        Version string or None if command not found.
    """
    try:
        result = subprocess.run(
            [cmd, version_flag],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode == 0:
            # Return first non-empty line
            output = result.stdout.strip() or result.stderr.strip()
            if output:
                return output.split("\n")[0]
        return None
    except Exception:
        return None
