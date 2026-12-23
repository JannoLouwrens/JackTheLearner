# Watch Jack — a live window on the owner's laptop
Owner, 2026-12-22: a window to watch him learn live, for any future training; it must never slow training; no videos, no wasted storage.

- `server.py` (stdlib only, systemd user unit `watch-jack`, 127.0.0.1:8765) finds runs, keeps up to 12 small brains for the 2 newest runs, streams poses.
- `player.py` plays a COPY of one saved brain on the CPU at nice 19. It exists only while the window is visible and is killed 12 s after it is hidden.
- `www/` is the page (three.js r169, self-hosted). Nothing is recorded. It cannot pause, slow or edit a run.
- Deploy: `rsync -a dashboard/watch/ asus:jack/watch/app/ && ssh asus 'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user restart watch-jack'`

**For a run to appear:** `~/jack/runs/ORDER/RUN/logs_NAME/…/config.yaml` with `ckpt_STEP.ckpt` files of at most 60 MB
(no replay inside), the first one early (say 2,000 decisions), and `~/jack/runs/ORDER/RUN/NAME.log` for the curve.
**ABOUT.json** beside the log explains the run to the owner in plain words: `title`, `why`, `how`, `pass`, `next` (one or two sentences each).
Every laptop run gets one.

Works for the Dreamer learner (sheeprl `dreamer_v3_5`): tested on cartpole (a trained brain, live) and in his own world E2CM-H
(untrained brain only). His world runs on its own env `~/jack/envs/watch-world` (mujoco 3.17.0) and its own code copy
`~/jack/watch/repo`; pull that copy when the world changes (`git fetch https://github.com/JannoLouwrens/JackTheLearner main && git checkout --detach FETCH_HEAD`: its `origin` is a stale local clone), or a new brain may not load. Eye H's learned name tables are
not in the checkpoint: `laptop.py life` writes them beside it (`logs_NAME/eyes/eye_STEP_SEED.json`, `in_world.EyeLog`), the server
copies env 0's next to each brain and the player loads them. A brain saved without its table plays with an empty one and the page
says so (`tests/test_watch_eye.py`).

Brain B (SAC): `experiments/watch_b.py` saves a copy of his actor (about 1 MB) at 2,000 and 20,000 decisions and 5,000 before each
50,000, one life of a run at a time, with eye H's tables and the reward of each life; `laptop_job.sh` turns it on for every `brainb`
job (`JACK_WATCH=<run folder>`), and the player plays it in numpy with the noise he trains with. Watching changes neither his lives nor
his learning (`tests/test_watch_b.py`). E4's filter arms live on unsaved: their actors are not the plain one. L7 (12-23) began before this
and saves no brains. The walkers (PPO) still need their own loader.
