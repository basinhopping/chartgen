# RUNBOOK

Literal commands, in order. Copy and paste them. Every block says what it does,
what you should see, and what to do when it goes wrong.

Conventions used below:

- `local$` runs on your Windows PC, in WSL (Ubuntu)
- `node$` runs on the GPU node after you SSH in
- Anything in `<angle brackets>` you replace

---

## 0. One-time local setup

### 0.1 Put the repo somewhere WSL can reach it fast

The project lives at `C:\chartgen`. WSL sees that as `/mnt/c/chartgen`, but
building a venv on `/mnt/c` is slow because of the filesystem bridge. Work from
the Linux filesystem and keep `C:\chartgen` as the copy you edit in VS Code.

```bash
local$ cp -r /mnt/c/chartgen ~/projects/chartgen
local$ cd ~/projects/chartgen
```

If you would rather have one copy only, stay on `/mnt/c/chartgen`; everything
works, just slower.

### 0.2 Create the environment

```bash
local$ cd ~/projects/chartgen
local$ make setup
```

**You should see** a `.venv/` directory and `core installed` at the end.

```bash
local$ source .venv/bin/activate
local$ make test
```

**You should see** `81 passed`. If anything fails, stop and read the failure
before going further; the suite is the thing that tells you the pipeline is
wired up correctly.

### 0.3 Write your `.env`

```bash
local$ make env
local$ nano .env
```

Change exactly one line, then save with `ctrl-o`, `enter`, `ctrl-x`:

```
CHARTGEN_SEC_USER_AGENT=Your Name your.email@example.com
```

**This is not optional.** The SEC answers requests without an identifying
User-Agent with HTTP 403. It looks like a permissions bug and it is not.

### 0.4 Start Postgres

```bash
local$ make db-up
local$ make db-migrate
local$ make db-health
```

**You should see** `127.0.0.1:5432 - accepting connections`, then five
migrations applied, then a health report with `"ok": true`.

If `make db-up` fails with a port conflict, something else is on 5432. Find it:

```bash
local$ sudo lsof -i :5432
```

Either stop that, or change `CHARTGEN_PG_PORT` in `.env` **and** the port
mapping in `docker-compose.yml`.

### 0.5 Pull the data

Start small to confirm the pipeline before spending an hour on the full corpus.

```bash
local$ make ingest-small
```

**You should see** per-filing lines like
`0000320193-24-000123: sections ['item1a', 'item7'] misses []`.

Then check the extraction hit rate in the report it prints at the end. If
`sections.item1a.hit_rate` is below about 0.8, stop and look at the miss
reasons — section extraction is the most fragile step and a low hit rate means
retrieval will have little to work with.

The full ingest, once the small one looks right:

```bash
local$ make ingest
local$ make db-health
```

**You should see** `counts` with thousands of facts and chunks, and
`embeddings_present: ok`.

---

## 1. The local loop (no GPU needed)

These all run on your PC, in seconds to minutes. Do this before booking node
time.

```bash
local$ make dataset-health      # the leakage check -- read the VERDICT
local$ make gate                # convergence gate
local$ make router-hashed       # full router experiment, 5 seeds, no weights
local$ make ask Q="What was Apple's revenue in 2023?"
local$ make serve-offline       # then open http://127.0.0.1:8000
```

`make dataset-health` is the one to run **every time you edit templates in
`datagen.py`**. It tells you whether the dataset still has headroom. See
`artifacts/findings/001_dataset_leakage.md` for why this matters more than it
sounds.

---

## 2. Node setup (one time)

### 2.1 Get on the node

```bash
local$ ssh hchristophersen@seas-gpu-node-01
```

### 2.2 Copy the project up

From your PC, in a **second** terminal (leave the SSH session open):

```bash
local$ cd ~/projects
local$ rsync -av --progress \
    --exclude '.venv' --exclude 'artifacts' --exclude 'data' \
    --exclude '__pycache__' --exclude '.git' \
    chartgen/ hchristophersen@seas-gpu-node-01:~/chartgen/
```

`rsync` rather than `scp` because re-running it only sends what changed, which
matters every time you push a fix. If `rsync` is not on the node, use:

```bash
local$ scp -r chartgen hchristophersen@seas-gpu-node-01:~/
```

### 2.3 Build the environment on the node

```bash
node$ cd ~/chartgen
node$ python3 -m venv .venv
node$ source .venv/bin/activate
node$ make setup-node
```

**You should see**, at the end, `torch <version> cuda True`.

If it prints `cuda False`, do **not** start a run. Go to section 5.1.

### 2.4 Check free space before anything else

```bash
node$ df -h ~
```

Your `/home` quota is 95 GB. The feature cache for this project is about 110 MB
per arm, which is nothing, but the old `xai-ids` folders are not. If free space
is under about 10 GB, clear something first — a run that fills the disk loses
both the run and its artifacts.

### 2.5 Point the node at your database

The node has no Postgres. Two options:

**Option A, recommended for now.** The router experiments do not need the
database at all. Run only router work on the node, and keep the database and the
demo local. Nothing more to do.

**Option B.** If you later need the full pipeline on the node, tunnel to your
PC's Postgres from the node:

```bash
local$ ssh -R 5432:localhost:5432 hchristophersen@seas-gpu-node-01
```

Then on the node, `CHARTGEN_PG_HOST=localhost` already works.

---

## 3. Running a night

### 3.1 Always preflight first

```bash
node$ cd ~/chartgen && source .venv/bin/activate
node$ make preflight
```

**You should see** `PREFLIGHT OK`. It checks four things that have actually
caused problems: another user on the GPUs, torch unable to allocate, low disk,
and the deadline.

If it says `PREFLIGHT FAILED`, read the lines marked `[FAIL]`. Do not launch.

### 3.2 Launch the batch

```bash
node$ make launch CONFIG=configs/sweeps/layer_sweep.yaml
```

This runs preflight again, resolves tonight's cutoff **once** so all four
workers share it, then creates a tmux session named `chartgen` with five
windows: `gpu0`..`gpu3` each running one shard, plus `watch`.

**You should see** `launched.` and a list of commands.

### 3.3 Detach and go to bed

```bash
node$ tmux attach -t chartgen        # look around
#   ctrl-b then n        next window
#   ctrl-b then 4        jump to the watch window
#   ctrl-b then d        DETACH -- the run keeps going
node$ exit                           # safe; tmux survives the disconnect
```

**The important one is `ctrl-b` then `d`.** That detaches. If you type `exit`
inside a window you kill that shard.

### 3.4 Check on it from anywhere

```bash
local$ ssh hchristophersen@seas-gpu-node-01
node$ cd ~/chartgen && source .venv/bin/activate
node$ make status                                   # last 12 runs
node$ tail -f artifacts/logs/sweep-gpu0-*.log       # live log, ctrl-c to stop watching
node$ nvidia-smi
```

### 3.5 Stop everything

The run stops itself at the cutoff: 08:00 on weekdays, 10:00 at weekends,
Pacific. To stop sooner:

```bash
node$ make stop
```

**You should see** `clean: none of your processes are on the GPUs`. If it says
otherwise, it prints the PIDs; investigate before leaving.

Stopping mid-sweep loses at most the configuration in flight. Everything
finished is already in `artifacts/runs/`, and re-launching resumes.

### 3.6 Override the deadline

```bash
node$ CHARTGEN_MAX_HOURS=4 make launch CONFIG=configs/sweeps/layer_sweep.yaml
node$ CHARTGEN_STOP_AT=2026-11-02T06:30 make launch CONFIG=...
node$ CHARTGEN_NO_DEADLINE=1 make launch CONFIG=...   # use sparingly
```

---

## 4. Pulling results back

```bash
local$ cd ~/projects/chartgen
local$ rsync -av hchristophersen@seas-gpu-node-01:~/chartgen/artifacts/ ./artifacts/
local$ rsync -av ./artifacts/ /mnt/c/chartgen/artifacts/
```

Then look at them:

```bash
local$ make status
local$ column -t -s, artifacts/runs/index.csv | less -S
local$ ls artifacts/results/
```

Each run also wrote a results document to `artifacts/results/<run_id>.md`, in
the format with findings first, then "How I found this", then detail, then the
comparison with the previous best.

Per the disk rule: once a file is on your PC, it may be deleted from the node.

```bash
node$ du -sh ~/chartgen/artifacts/cache     # the feature cache is the big one
node$ rm -rf ~/chartgen/artifacts/cache     # safe; it rebuilds
```

---

## 5. When things go wrong

### 5.1 `torch.cuda.is_available()` is False, or allocation fails

This node has had a daemon from another student's work holding the GPUs. The
symptom is either `cuda False` or `is_available() == True` but an allocation
that fails — which is why `preflight.sh` actually allocates a tensor rather
than trusting the flag.

```bash
node$ nvidia-smi
node$ nvidia-smi --query-compute-apps=pid,used_memory --format=csv
node$ ps -o user=,pid=,cmd= -p <pid>
```

If the owner is you, kill it. If it is someone else, **do not** kill it — that is
the rule about not obstructing other users, and it cuts both ways. Use Colab for
the night, or wait.

```bash
node$ nvidia-smi --query-gpu=index,name --format=csv   # confirm 4 GPUs visible
```

### 5.2 `no space left on device`

```bash
node$ df -h ~
node$ du -sh ~/* | sort -h | tail -20
node$ rm -rf ~/chartgen/artifacts/cache
```

Deletes succeed while writes fail, so cleaning up works even when the disk is
full.

### 5.3 The sweep stopped early

That is the deadline working. Check:

```bash
node$ grep -i "STOP" artifacts/logs/sweep-gpu*.log | tail
```

Re-launch and it resumes from the registry.

### 5.4 A single seed failed but the others finished

Expected and handled: the failure is recorded, the other seeds are reported, and
`n` in the results table shows how many actually ran. Look at
`history.failures` in the run record for the traceback.

### 5.5 403 from the SEC

`CHARTGEN_SEC_USER_AGENT` is missing or has no email. Section 0.3.

### 5.6 Section extraction hit rate is low

```bash
local$ python -m chartgen.cli ingest --tickers AAPL --years 1 2>&1 | tail -40
```

Read `sections.item1a.miss_reasons`. `no Item heading matched` means the filing
format is unusual; `span below minimum length` usually means the section is
incorporated by reference. Both are reported rather than stored as a bad
section, which is the correct behaviour — but if it is most filings, the
heuristics in `sections.py` need another case.

### 5.7 Retrieval returns nothing

```bash
local$ make db-health
```

Look at `embedding_dim`. A `MISMATCH` there means `CHARTGEN_EMBED_MODEL` and the
`vector(n)` column disagree, and retrieval will return nonsense rather than
error. Fix the dimension in `sql/003_embeddings.sql` and re-migrate.

---

## 6. Before the presentation

### 6.1 Make the demo work without the network

Vega-Lite loads from a CDN. A lecture room is a bad place to find out the
network is blocked.

```bash
local$ cd src/chartgen/demo/static
local$ curl -O https://cdn.jsdelivr.net/npm/vega@5.30.0/build/vega.min.js
local$ curl -O https://cdn.jsdelivr.net/npm/vega-lite@5.21.0/build/vega-lite.min.js
local$ curl -O https://cdn.jsdelivr.net/npm/vega-embed@6.26.0/build/vega-embed.min.js
```

Then edit the three `<script src=...>` tags in `index.html` to
`/static/vega.min.js` and so on.

### 6.2 Record a backup

Run the demo, screen-record the three questions plus the clarification turn, and
keep the file on the laptop. The plan commits to having this in reserve.

### 6.3 Rehearse the stop

```bash
local$ make serve
# ctrl-c
local$ make serve
```

The server sets `allow_reuse_address`, so restarting immediately works rather
than failing with "address already in use" in front of the room.
