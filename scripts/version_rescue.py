"""version_rescue.py KERNEL VERSION FILE OUT PIN KEY [HOURS]   bring home FILE of one VERSION of a kernel whose name a later push took over (J73, 01-01: two pushes in one second).

Run with /data/venvs/kaggle/bin/python. Polls every 5 minutes, for HOURS at most. Writes OUT only if every cell in the file is rc 0 and its key ends in |KEY; else says STOP and writes nothing.
"""
import json
import sys
import time
from pathlib import Path


def fetch(kernel, version, name):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        r = ApiDownloadKernelOutputRequest()
        r.owner_slug, r.kernel_slug = kernel.split("/")
        r.version_number, r.file_path = int(version), name
        got = k.kernels.kernels_api_client.download_kernel_output(r)
    return json.loads(got.content)


def whole(d, key) -> bool:
    c = d.get("cells") or {}
    return len(c) == 3 and all(k.endswith("|" + key) and v.get("rc") == 0 and not v.get("error") for k, v in c.items())


if __name__ == "__main__":
    kernel, version, name, out, pin, key = sys.argv[1:7]
    end, said = time.time() + 3600 * float(sys.argv[7] if len(sys.argv) > 7 else 11.5), None
    while time.time() < end:
        try:
            d = fetch(kernel, version, name)
        except Exception as e:                                 # no output before the session ends
            why = f"{type(e).__name__}: {str(e)[:40]}"
            if why != said:
                print(time.strftime("%FT%TZ", time.gmtime()), "not yet:", why, flush=True)
            said = why
            time.sleep(300)
            continue
        if len(d.get("cells") or {}) < 3:                      # a partial file: the session still writes
            time.sleep(300)
            continue
        if not whole(d, key):
            sys.exit(f"STOP: {kernel} version {version} is home but not whole cells of {key}: {[(k, v.get('rc')) for k, v in d['cells'].items()]}")
        Path(out).write_text(json.dumps(dict(d, pin=pin, job_id=f"{kernel}/{version}")))
        sys.exit(print(time.strftime("%FT%TZ", time.gmtime()), "HOME", out))
    sys.exit("STOP: it did not come home in time")
