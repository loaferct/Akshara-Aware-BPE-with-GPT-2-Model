#!/bin/bash
# Runs on the PC: stays connected to Colab and saves the training log here
# every 2 minutes. Stops by itself when the Colab session has ended.
cd "$(dirname "$0")" || exit 1
COLAB=.venv/bin/colab
rm -f ended.log

# Until Google Drive is connected, only send a short message every 30 seconds,
# so that the Drive sign-in is not blocked.
wait_for_drive() {
  until $COLAB exec -s gpt2 --timeout 0 2>&1 <<< "import os; print('drive connected:', os.path.isdir('/content/drive/MyDrive'))" | tee /dev/stderr | grep -q "drive connected: True"; do
    sleep 30
  done
}

# Stay connected: run the keeper again whenever it finishes or the connection drops.
# (Colab ended our session about 20 minutes after the connection was lost.)
{ wait_for_drive
while true; do
  echo "--- connecting $(date)"
  $COLAB exec -s gpt2 --timeout 400 -f colab_keeper.py < /dev/null 2>&1 | tail -n 3
  echo "--- client stopped, exit code ${PIPESTATUS[0]}, $(date)"
  sleep 5
done; } >> keeper_client.log 2>&1 &
CLIENT=$!

gone=0
while [ $gone -lt 5 ]; do
  # count only a clear "no sessions" answer, so an internet problem does not stop us
  if timeout 60 $COLAB usage < /dev/null 2>&1 | tee usage.log | grep -q "Active assignments: 0"; then
    gone=$((gone + 1))
  else
    gone=0
  fi
  timeout 60 $COLAB download -s gpt2 /content/train.log train.log < /dev/null > /dev/null 2>&1
  date > last_check.log
  sleep 120
done
kill $CLIENT
echo "Colab session ended: $(date)" > ended.log
