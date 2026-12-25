# Colab CLI CPU smoke

The runner currently refuses allocation before invoking the CLI. The local preflight checks the installed CLI version without authenticating. The smoke flow is exercised with a fake CLI and a per-run synthetic text marker.

## Install and replay on Linux

From the DenialGuard worktree, use Git and `uv` to stage the tool under the ignored, owner-only `artifacts/colab-tooling` directory. The installer checks out the official CLI at `8ba63ff1702dc15a7ac47bf68d187ca826f1d9b7`, installs private CPython 3.12.12 without publishing a binary to the user bin directory, and syncs the upstream lock into a separate venv. The upstream lock selects a Git build of `jupyter-kernel-client` 0.8.0 at `f18e982c3265df5e923aa9def101ab3fd737e139`, while the CLI wheel requires 0.9.0. The installer replaces that dependency with the published 0.9.0 wheel, verified by SHA-256, and checks package compatibility. The installed CLI reports `0.8.2.dev10+g8ba63ff17`. Git, uv, network access to the official sources, and writable `/dev/shm` for the runner are required.

```bash
bash scripts/colab_cli_install.sh
python3 scripts/colab_cli_smoke.py --preflight
python3 -m unittest discover -s tests -p test_colab_cli_smoke.py -v
python3 scripts/colab_cli_smoke.py
```

The final command exits 1 with the allocation gate message. The binary is `$PWD/artifacts/colab-tooling/.venv/bin/colab`. The installer uses the upstream dependency lock and the explicitly hashed replacement wheel. Build isolation resolves the upstream project's declared build requirements.

## Allocation gate

- At this pin, `new` accepts `--session`, accelerator choices and high memory. It defaults to CPU and standard memory. The tunnel client's allocation URL carries a generated notebook hash, variant, accelerator and optional shape. It has no included-only selector, unit cap, or runtime expiry. `COLAB_CLI_REQUEST_TIMEOUT` bounds individual HTTP calls. `COLAB_CLI_ASSIGN_RETRIES=0` disables allocation POST retries. A client timeout or exit can leave an assignment live. [Session command](https://github.com/googlecolab/google-colab-cli/blob/8ba63ff1702dc15a7ac47bf68d187ca826f1d9b7/src/colab_cli/commands/session.py) · [Allocation request](https://github.com/googlecolab/google-colab-cli/blob/8ba63ff1702dc15a7ac47bf68d187ca826f1d9b7/src/colab_cli/client.py)
- `usage` reads account-level `/tun/m/ccu-info` through the same credential as the tunnel allocation. The CLI exposes the balance and current rate rounded to two decimal places, plus assignment count. A balance difference cannot identify the source of units or bound billing, and accounting updates may lag teardown. An idle rate of zero carries no estimate of the next runtime's price. [Usage display](https://github.com/googlecolab/google-colab-cli/blob/8ba63ff1702dc15a7ac47bf68d187ca826f1d9b7/src/colab_cli/consumption.py)
- The manager's decision point is whether Google can provide a documented, enforceable included-only limit of at most two units and a server-side lifetime within the 10-minute allowance, including when the initiating process cannot clean up. Keep allocation disabled until that evidence is available and a supported allocation path implements it. A short observed run, an available balance, or an agreement to accept possible overage cannot satisfy this gate. The runner exposes no override.

## Owner account and private terminal

The manager owns all authentication and live commands. Use an owner-controlled terminal without session recording, shell tracing, or shared stdout and stderr capture. The pinned CLI's default `--auth oauth2` first looks in its native OS keyring for the shared `google-colab-cli` entry. A different Python venv can reuse the same entry. There is no per-venv account selection. If sign-in is required, the CLI prints a Google OAuth URL on stderr. Open it privately in a browser signed in to the intended entitled account, review the scopes, and paste the one-time code into the same private terminal. The prompt uses ordinary `input()` and can echo the code. Google displays it on an HTTPS landing page. The CLI uses an outbound exchange and starts no local callback listener. The requested scopes include `cloud-platform`, `colaboratory` and `drive.file`. [Pinned OAuth implementation](https://github.com/googlecolab/google-colab-cli/blob/8ba63ff1702dc15a7ac47bf68d187ca826f1d9b7/src/colab_cli/auth.py)

The CLI probes Linux Secret Service lock state and allows 30 seconds for a keyring operation. A missing, locked or unwritable store can trigger repeat prompts, including on stop and verification. Backend discovery in the implementation environment returned `keyring.backends.fail.Keyring`. This was a backend-class check with no credential read or write. The manager must verify native keyring availability and reuse in the actual execution environment. The pinned CLI can migrate a legacy `~/.config/colab-cli/token.json` from its effective home. Use a fresh owner-only home so private checks cannot migrate an existing legacy file. Avoid token inspection, plaintext keyrings, logout, ADC, custom OAuth clients, Drive mounting, and purchase commands.

For a separate manager-authorized account check, use the absolute binary path, a disposable owner-only home on `/dev/shm`, and an equally private `XDG_CONFIG_HOME`. Keep the owner's supported native keyring and D-Bus connection available. Before invoking the CLI, seed `$HOME/.config/colab-cli/settings.json` with `{"enable_update_check": false}`. The CLI writes its own redacted debug log in that home even without `--logtostderr`. Keep the authorization URL, code, account identity, diagnostics, and endpoint IDs in the private terminal. Use the browser to confirm the account's actual entitlement, included grant and balance with no pay-as-you-go flow. The hidden `whoami` command reports identity, scopes and expiry. It refreshes credentials and calls Google's tokeninfo endpoint internally, so the owner should use it only in that private terminal. There is no dedicated CLI login command. [Identity command](https://github.com/googlecolab/google-colab-cli/blob/8ba63ff1702dc15a7ac47bf68d187ca826f1d9b7/src/colab_cli/commands/utility.py)

After identity is established, repeat the manager's authorized `usage` and `sessions` checks in separate processes using `--auth oauth2 --no-public-api` before the command and `</dev/null` to exercise unattended reuse. A prompt, keyring warning, error, or unknown listing fails preflight. An existing account is eligible only when it has zero assignments, zero current rate, at least two verified included units, and the owner can keep the account idle in every browser, CLI and other client during the smoke. Leave existing sessions alone. Account checks establish reuse and an idle baseline. Allocation remains subject to the provider gate.

## Smoke behavior and recovery

The flow behind the gate reserves 100 seconds inside one 600-second local monotonic budget for stop, verification and a final usage snapshot. It takes a baseline listing and usage reading, calls `new -s NAME` once, checks the exact name and the server's standard CPU assignment, then records the active rate. It aborts if the displayed baseline delta has already reached two units or the active rate projects above two units over ten minutes. It uses these verified command forms with the same name throughout.

```text
new -s NAME
sessions
usage
upload -s NAME NAME-in.txt NAME-in.txt
exec -s NAME --timeout 25 -f marker.py
exec -s NAME --timeout 25 -f marker.ipynb
download -s NAME NAME-out.txt returned.txt
stop -s NAME_OR_CONFIRMED_ENDPOINT
sessions
usage
```

The Python script reads the uploaded marker, checks its digest and writes the returned file. The notebook hashes that file independently. The runner checks script stdout, notebook stdout and the CLI-produced `marker_output.ipynb`, then compares the download with the original bytes and SHA-256. The marker and generated code are synthetic. No project data, model, dependencies or persistent runtime setup are transferred.

The runner closes stdin, suppresses raw child output, and uses a private temporary home on Linux shared memory for upstream logs, generated files and session state. The upstream CLI requires a private session-state file containing a runtime proxy token while the runtime exists. The runner never reads or reports that token and removes the temporary home at normal exit. OAuth credentials are handled by the native OS keyring. If the process receives SIGINT, SIGTERM, SIGHUP or a command times out, it kills the local CLI process group and moves into bounded teardown. A failed stop can still be followed by a successful server verification. The final reported balance delta is the observed rounded account value.

If allocation fails before the CLI records its name, a new orphan can appear as `[?]` or materialize after an empty server listing. The runner attempts the unique name and uses an endpoint only when the CLI maps it to that name. It reports unverified teardown if it cannot establish ownership and absence. The manager should privately reconcile against the preflight assignment list and retry the read after a suspected late allocation. Once the manager can attribute an endpoint to the smoke, use `stop -s ENDPOINT`, list again to confirm absence, and take a final usage reading. The owner can also delete an attributed runtime from Colab's runtime management UI if terminal auth fails. A lost host, SIGKILL, network outage, late response or exhausted cleanup window can require this manual recovery.
