"""Runs on Colab. Waits for Google Drive, copies the saved checkpoints to this
machine, then starts colab_run.py, which continues from the newest one."""
import subprocess

subprocess.Popen(["bash", "-c", """
DRIVE=drive/MyDrive/nepali-gpt2
until ls $DRIVE/ckpt_*.pt; do sleep 5; done
mkdir -p out
for f in $DRIVE/ckpt_*.pt; do
  until cp $f out/ && cmp $f out/$(basename $f); do sleep 10; done
  touch -r out/$(basename $f) copied_$(basename $f)   # already in Drive
done
cp $DRIVE/train.log train_before.log
python -u colab/colab_run.py
"""], cwd="/content", start_new_session=True, stdout=open("/content/resume.log", "w"), stderr=subprocess.STDOUT)
print("resume job started")
