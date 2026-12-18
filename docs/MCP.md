# Driving fqtl from an AI assistant (MCP)

`fqtl mcp` serves fqtl's commands as [Model Context Protocol](https://modelcontextprotocol.io)
tools on stdin/stdout. Register it with a client, for example Claude Code:

```bash
claude mcp add fqtl -- fqtl mcp
```

| Tool | What it does |
|---|---|
| `commands` | the subcommands, or one command's flags (help, default, choices) |
| `job_start` | checks a command's flags with fqtl's own parser, then starts it as a background job; refuses if any `{output}.*` file exists. Positional arguments (`merge`'s shard prefixes) go by name, like flags |
| `job_status`, `job_wait`, `job_cancel` | a job's state and the end of its log; wait (up to 120 s per call); stop it |
| `results` | a finished run's parameters, credible sets with their top variants and PIPs, and the highest-PIP variants |

A job runs fqtl's own binary in its own process group, logs to `{output}.log`, and leaves
`{output}.cmd.sh` to replay it. Jobs end when the server ends.

## Batch runs (Slurm or local)

Four more tools fan a command out as tasks: the shards of a fit plus the merge that joins
them, or a grid of commands (for example simulations over seeds). Tasks run as Slurm job
arrays, or as background processes on the server's machine (`executor: local`).

| Tool | What it does |
|---|---|
| `batch_submit` | `command`, `flags`, then `shards: N` (N fit shards, then a merge into `output` once they all end) or `tasks: [{...}, ...]` (one task per object, its flags over `flags`); `executor: slurm\|local`; resources `threads`, `mem_gb`, `time_mins`, `partition`, `account`, `prologue` (shell lines before each task, e.g. `module load ...`), `max_running`. Every task is checked with fqtl's parser before anything is submitted |
| `batch_status` | a run's tasks by state (done, failed, running, pending, ending, lost, cancelled), each failed or lost task's exit and log tails (Slurm's own log too, which tells of a memory limit), and the merge's state; with no run, every run. A Slurm task found gone from the queue without a visible `exit.json` is `ending` for two minutes (a shared file system can show the file late), then `lost` |
| `batch_resubmit` | runs again every task that did not finish, keeping the earlier attempts, optionally with more time, memory or threads; refused while tasks are queued or running, or if their inputs changed |
| `batch_cancel` | cancels a run's own job arrays, by id |

A run lives in `fqtl-runs/<name>/`, under the server's working folder: the tasks, a copy of the
binary they run (so a rebuild does not change a queued run), each task's log, and the
`exit.json` its wrapper writes however the task ends. Those files, not the queue, decide whether
a task finished, so a run outlives the server that submitted it. A task that Slurm stops and
queues again runs again. A task whose inputs changed
since the run was submitted does not run. Defaults for the resources can
go in `~/.config/fqtl/slurm.json`, with the same keys (e.g. `{"partition": "general",
"account": "mylab", "max_running": 50}`); a call's own values come first.

Run the server where `sbatch` works, usually a login node, with the cluster's paths. If that
node's C library is too old for a binary built elsewhere, build a static one:

```bash
rustup target add x86_64-unknown-linux-musl
CC_x86_64_unknown_linux_musl=gcc cargo build --release --target x86_64-unknown-linux-musl
# target/x86_64-unknown-linux-musl/release/fqtl runs on any x86-64 Linux
```
