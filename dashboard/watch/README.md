# Watch Jack — a live window on the owner's laptop
Owner, 2026-12-22: a window to watch him learn live, for any future training; it must never slow training; no videos, no wasted storage.

- `server.py` (stdlib only, systemd user unit `watch-jack`, 127.0.0.1:8765) finds runs, keeps up to 12 small brains for the 2 newest runs, streams poses.
- `player.py` plays a COPY of one saved brain on the CPU at nice 19. It exists only while the window is visible and is killed 12 s after it is hidden.
- `www/` is the page (three.js r169, self-hosted). Nothing is recorded. It cannot pause, slow or edit a run.
- Deploy: `rsync -a dashboard/watch/ asus:jack/watch/app/ && ssh asus 'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user restart watch-jack'`

**For a run to appear:** `~/jack/runs/ORDER/RUN/logs_NAME/…/config.yaml` with `ckpt_STEP.ckpt` files of at most 60 MB
(no replay inside), the first one early (say 2,000 decisions), and `~/jack/runs/ORDER/RUN/NAME.log` for the curve.
Works today for the Dreamer learner (sheeprl `dreamer_v3_5`), tested on cartpole only. His own world is coded for but NOT yet
tested. Brain B (SAC) and the walkers (PPO) need their own loader in `player.py`.
