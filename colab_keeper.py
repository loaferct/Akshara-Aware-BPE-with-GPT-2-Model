"""Runs on Colab for 100 seconds at a time; keep_connected.sh starts it again and again.
It prints often so the connection is never silent. When training has ended it checks
that the results are in Google Drive, then turns the GPU off so it stops using units."""
import os
import shutil
import time

from google.colab import drive, runtime

OUT = "/content/out"
DRIVE = "/content/drive/MyDrive/nepali-gpt2"
if os.path.exists("/content/DRIVE_DIR"):  # another job can choose its own folder
    DRIVE = open("/content/DRIVE_DIR").read().strip()


def finish():
    time.sleep(150)  # let the copier finish
    for attempt in range(36):  # keep trying for up to 3 hours if Drive has a problem
        try:
            for name in os.listdir(OUT):
                src, dst = f"{OUT}/{name}", f"{DRIVE}/{name}"
                if not os.path.exists(dst) or os.path.getsize(src) != os.path.getsize(dst):
                    shutil.copyfile(src, dst)
            shutil.copyfile("/content/train.log", f"{DRIVE}/train.log")
            break
        except OSError as e:
            print("Drive problem, trying again:", e, flush=True)
            time.sleep(300)
    drive.flush_and_unmount()  # wait until everything is uploaded
    runtime.unassign()         # release the GPU


for i in range(5):
    if os.path.exists("/content/RUN_ENDED"):
        finish()
        break
    print("alive", time.ctime(), flush=True)
    time.sleep(20)
