#!/usr/bin/env python3
"""Guarded CPU marker smoke for the pinned Google Colab CLI (Linux)."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid


VERSION = "0.8.2.dev10+g8ba63ff17"
CLI = Path(__file__).resolve().parents[1] / "artifacts/colab-tooling/.venv/bin/colab"
MAX_SECONDS = 600
CLEANUP_SECONDS = 100
MAX_UNITS = Decimal("2")
EMPTY = "[colab] No active sessions found on server."
SESSION = re.compile(
    r"\[([\w?\-]+)\] ([\w\-]+) \| Hardware: (\w+) \| Shape: (Standard|High-RAM)"
    r" \| Variant: (DEFAULT|GPU|TPU)", re.ASCII
)
USAGE = re.compile(
    r"Current balance: (\d+\.\d{2}) compute units\n"
    r"Usage rate: (\d+\.\d{2})/hr\nActive assignments: (\d+)", re.ASCII
)


class SmokeError(Exception):
    """An error safe to report without relaying upstream output."""


@dataclass
class Budget:
    end: float
    interrupted: int = 0

    def check(self, deadline, cleanup=False):
        if self.interrupted and not cleanup:
            raise SmokeError(f"Interrupted by signal {self.interrupted}")
        left = deadline - time.monotonic()
        if left <= 0:
            raise SmokeError("Wall-clock allowance exhausted")
        return left


@contextmanager
def handle_signals(budget):
    def mark(signum, _frame):
        budget.interrupted = signum

    old = {sig: signal.signal(sig, mark) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


class Colab:
    def __init__(self, binary, directory, budget):
        self.binary = binary
        self.directory = directory
        self.budget = budget
        config = directory / ".config" / "colab-cli"
        config.mkdir(parents=True, mode=0o700)
        (config / "settings.json").write_text(
            '{"enable_update_check": false}\n', encoding="utf-8"
        )
        self.env = os.environ.copy()
        self.env.pop("PYTHON_KEYRING_BACKEND", None)
        self.env.update(
            HOME=str(directory),
            XDG_CONFIG_HOME=str(directory / ".config"),
            NO_COLOR="1",
            TERM="dumb",
            COLAB_CLI_ASSIGN_RETRIES="0",
            COLAB_CLI_REQUEST_TIMEOUT="10",
        )

    def call(self, *args, limit=20, cleanup=False):
        deadline = min(
            time.monotonic() + limit,
            self.budget.end - (0 if cleanup else CLEANUP_SECONDS),
        )
        self.budget.check(deadline, cleanup)
        try:
            process = subprocess.Popen(
                [self.binary, "--auth", "oauth2", "--no-public-api", *args],
                cwd=self.directory,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            raise SmokeError(f"Could not launch colab {args[0]}") from None
        try:
            while True:
                left = self.budget.check(deadline, cleanup)
                try:
                    stdout, stderr = process.communicate(timeout=min(left, 0.2))
                    break
                except subprocess.TimeoutExpired:
                    continue
            self.budget.check(deadline, cleanup)
        except SmokeError as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            # Reap the direct child in the remaining overall budget. Never wait
            # for EOF from a descendant that inherited either pipe.
            try:
                process.wait(timeout=max(0, min(0.2, self.budget.end - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
            raise SmokeError(f"colab {args[0]}: {exc}") from None
        finally:
            process.stdout.close()
            process.stderr.close()

        # The upstream OAuth prompt is on stderr and stdout. Never relay either
        # stream. Fall back to manual recovery if cached auth is unavailable.
        if "Enter the authorization code" in stdout or stderr.strip():
            raise SmokeError(f"colab {args[0]} produced private diagnostics")
        if process.returncode:
            raise SmokeError(f"colab {args[0]} exited with status {process.returncode}")
        return stdout

    def sessions(self, **kwargs):
        output = self.call("sessions", **kwargs).strip()
        if output == EMPTY:
            return {}
        sessions = {}
        for line in output.splitlines():
            match = SESSION.fullmatch(line)
            if not match or match[2] in sessions:
                raise SmokeError("Unexpected session listing")
            sessions[match[2]] = (match[1], match[3], match[4], match[5])
        if not sessions:
            raise SmokeError("Empty session listing")
        return sessions

    def usage(self, **kwargs):
        match = USAGE.fullmatch(self.call("usage", **kwargs).strip())
        if not match:
            raise SmokeError("Unexpected account usage output")
        return Decimal(match[1]), Decimal(match[2]), int(match[3])


def require_provider_cap():
    raise SmokeError(
        "Allocation disabled: the pinned CLI cannot enforce an included-only "
        "2-unit cap or a 10-minute server-side lifetime"
    )


def execute_markers(cli, name):
    marker = f"DenialGuard Colab smoke {name}\n".encode()
    digest = hashlib.sha256(marker).hexdigest()
    inbound = f"{name}-in.txt"
    outbound = f"{name}-out.txt"
    (cli.directory / inbound).write_bytes(marker)
    script_line = f"SCRIPT_SHA256={digest}"
    notebook_line = f"NOTEBOOK_SHA256={digest}"
    script = (
        "from hashlib import sha256\n"
        "from pathlib import Path\n"
        f"marker = Path({inbound!r}).read_bytes()\n"
        f"assert sha256(marker).hexdigest() == {digest!r}\n"
        f"Path({outbound!r}).write_bytes(marker)\n"
        'print("SCRIPT_SHA256=" + sha256(marker).hexdigest())\n'
    )
    cell = (
        "from hashlib import sha256\n"
        "from pathlib import Path\n"
        f'marker = Path({outbound!r}).read_bytes()\n'
        'print("NOTEBOOK_SHA256=" + sha256(marker).hexdigest())\n'
    )
    (cli.directory / "marker.py").write_text(script, encoding="utf-8")
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "metadata": {},
        "cells": [{
            "id": "marker-smoke", "cell_type": "code", "source": cell,
            "metadata": {}, "execution_count": None, "outputs": [],
        }],
    }
    (cli.directory / "marker.ipynb").write_text(json.dumps(notebook), encoding="utf-8")

    cli.call("upload", "-s", name, inbound, inbound)
    output = cli.call("exec", "-s", name, "--timeout", "25", "-f", "marker.py", limit=60)
    if output.splitlines().count(script_line) != 1:
        raise SmokeError("Script output did not match the marker digest")
    output = cli.call("exec", "-s", name, "--timeout", "25", "-f", "marker.ipynb", limit=60)
    if output.splitlines().count(notebook_line) != 1:
        raise SmokeError("Notebook stdout did not match the marker digest")
    try:
        executed = json.loads((cli.directory / "marker_output.ipynb").read_text(encoding="utf-8"))
        [executed_cell] = executed["cells"]
        [stream] = executed_cell["outputs"]
        output_text = "".join(stream["text"])
        notebook_matches = (
            executed_cell["id"] == "marker-smoke"
            and stream["output_type"] == "stream"
            and stream["name"] == "stdout"
            and output_text.strip() == notebook_line
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        notebook_matches = False
    if not notebook_matches:
        raise SmokeError("Executed notebook output did not match the marker digest")
    cli.call("download", "-s", name, outbound, "returned.txt")
    with (cli.directory / "returned.txt").open("rb") as stream:
        returned = stream.read(len(marker) + 1)
    if returned != marker or hashlib.sha256(returned).hexdigest() != digest:
        raise SmokeError("Downloaded marker did not match the uploaded bytes")
    return digest


def reconcile(cli, name, confirmed):
    """Stop only an endpoint mapped to our unique name, or try that name."""
    stopped_by_name = False
    for _ in range(3):
        try:
            cli.call("stop", "-s", confirmed or name, limit=13, cleanup=True)
            stopped_by_name = confirmed is None
        except SmokeError:
            pass  # The stop can have succeeded even if the CLI returned an error.
        try:
            active = cli.sessions(limit=10, cleanup=True)
        except SmokeError:
            continue
        if not active and (confirmed is not None or stopped_by_name):
            return
        named = [endpoint for endpoint, fields in active.items() if fields[0] == name]
        if len(named) == 1:
            confirmed = named[0]
        # A timed-out new can leave an orphan or materialize after an empty list.
        # Do not infer ownership from an account-wide difference.
    raise SmokeError(f"Teardown unverified for {name}. Reconcile privately with colab sessions")


def run_smoke(cli):
    # There is deliberately no command-line override. Tests replace this check
    # in-process with a stub and use a fake CLI for every subprocess.
    require_provider_cap()
    if cli.sessions():
        raise SmokeError("The account already has active assignments")
    before, rate, count = cli.usage()
    if rate != 0 or count != 0 or before < MAX_UNITS:
        raise SmokeError("Account must be idle with at least 2 included units")
    name = f"dg-smoke-cpu-{uuid.uuid4().hex}"
    confirmed = None
    digest = None
    after = None
    measured_rate = None
    errors = []
    print(f"Session {name}", flush=True)
    try:
        cli.call("new", "-s", name, limit=45)
        active = cli.sessions()
        named = [endpoint for endpoint, fields in active.items() if fields[0] == name]
        if len(named) == 1:
            confirmed = named[0]
        if len(active) != 1 or active.get(confirmed) != (name, "CPU", "Standard", "DEFAULT"):
            raise SmokeError("Expected exactly one named standard CPU assignment")
        during, measured_rate, count = cli.usage()
        if count != 1 or not 0 <= before - during < MAX_UNITS:
            raise SmokeError("Unexpected assignment count or balance during the smoke")
        if measured_rate * MAX_SECONDS / 3600 > MAX_UNITS:
            raise SmokeError("Observed rate projects above 2 units for the wall-clock allowance")
        digest = execute_markers(cli, name)
    except SmokeError as exc:
        errors.append(str(exc))
    except OSError:
        errors.append("Could not read or write smoke marker files")
    finally:
        try:
            reconcile(cli, name, confirmed)
        except SmokeError as exc:
            errors.append(str(exc))
        try:
            after, rate, count = cli.usage(limit=15, cleanup=True)
            if count != 0 or rate != 0 or not 0 <= before - after <= MAX_UNITS:
                errors.append("Account usage did not confirm an idle state and a 0–2 unit delta")
        except SmokeError as exc:
            errors.append(f"Could not verify post-stop usage. {exc}")

    if after is not None:
        print(f"Account balance before {before}, after {after}, delta {before - after} units")
    if measured_rate is not None:
        print(f"Reported active account rate {measured_rate} units/hour")
    if cli.budget.interrupted:
        errors.append(f"Received signal {cli.budget.interrupted}")
    if errors:
        raise SmokeError(". ".join(errors))
    print(f"Marker SHA-256 {digest}. Named CPU session stopped and account listing empty")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Check the local CLI version only")
    args = parser.parse_args()
    started = time.monotonic()
    budget = Budget(started + MAX_SECONDS)
    try:
        # Keep upstream session/proxy state and redacted debug logs in a private
        # temporary directory on Linux shared memory, outside the repository.
        with handle_signals(budget), tempfile.TemporaryDirectory(
            prefix="dg-colab-", dir="/dev/shm"
        ) as directory:
            cli = Colab(CLI, Path(directory), budget)
            if args.preflight:
                if cli.call("version", limit=10).strip() != f"Version: {VERSION}":
                    raise SmokeError("Unexpected Colab CLI version")
                print(f"Local Colab CLI {VERSION} at {CLI}. Allocation is disabled")
            else:
                run_smoke(cli)
    except (SmokeError, OSError) as exc:
        reason = str(exc) if isinstance(exc, SmokeError) else "Private CLI workspace unavailable"
        print(reason, file=sys.stderr)
        return 128 + budget.interrupted if budget.interrupted else 1
    finally:
        if not args.preflight:
            print(f"Elapsed {time.monotonic() - started:.2f} seconds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
