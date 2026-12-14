"""Runs on Colab. Starts two background jobs: the training, and a copier that
puts the results in Google Drive as soon as Drive is connected."""
import subprocess


def background(script):
    subprocess.Popen(["bash", "-c", script], cwd="/content", start_new_session=True)


background("""
mkdir -p out
until [ -e PREP_DONE ]; do sleep 5; done   # wait for the data
for attempt in 1 2 3; do
  python -u training/train.py --out out --steps 20000 >> train.log 2>&1 && break
  echo "attempt $attempt failed" >> train.log
  sleep 10
done
touch RUN_ENDED
""")

background("""
DRIVE=drive/MyDrive/nepali-gpt2
until [ -d drive/MyDrive ]; do sleep 5; done
mkdir -p $DRIVE && cp -r model.py inference/generate.py nepbpe tokenizer $DRIVE/
while true; do
  ended=no; [ -e RUN_ENDED ] && ended=yes
  for f in out/*.pt; do
    # copy files that are new and have finished being written
    if [ -e $f ] && [ $f -nt copied_$(basename $f) ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 30 ]; then
      touch -r $f stamp && cp $f $DRIVE/ && touch -r stamp copied_$(basename $f) && echo "$(date) copied $f" >> copy.log
    fi
  done
  cp train.log $DRIVE/
  if [ $ended = yes ] && [ -z "$(find out -name '*.pt' -mmin -1)" ]; then touch COPY_DONE; break; fi
  sleep 60
done
""")
print("started")
