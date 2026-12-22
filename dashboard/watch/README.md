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
`~/jack/watch/repo`; pull that copy when the world changes, or a new brain may not load. NOT carried over: MouthEye's learned
name tables are not in the checkpoint, so a brain trained on eye H would be shown with an empty table and may look worse than it
is; save the tables beside the checkpoint and load them in `player.py`. Brain B (SAC) and the walkers (PPO) need their own loader.
