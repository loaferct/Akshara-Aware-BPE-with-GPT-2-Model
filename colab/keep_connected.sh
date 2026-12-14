#!/bin/bash
# Runs on the PC: stays connected to Colab and saves the training log here
# every 2 minutes. Stops by itself when the Colab session has ended.
cd "$(dirname "$0")/.." || exit 1   # the project folder
mkdir -p logs
COLAB=.venv/bin/colab
rm -f logs/ended.log

# Stay connected: run the keeper again whenever it finishes or the connection drops.
# A healthy round takes under 2 minutes; after 4 minutes a stuck one is replaced.
# (Colab ended our session about 20 minutes after the connection was lost.)
while true; do
  echo "--- connecting $(date)"
  timeout 240 $COLAB exec -s gpt2 --timeout 230 -f colab/colab_keeper.py < /dev/null 2>&1 | tail -n 3
  echo "--- client stopped, exit code ${PIPESTATUS[0]}, $(date)"
  sleep 5
done >> logs/keeper_client.log 2>&1 &
CLIENT=$!

gone=0
while [ $gone -lt 5 ]; do
  # count only a clear "no sessions" answer, so an internet problem does not stop us
  if timeout 60 $COLAB usage < /dev/null 2>&1 | tee logs/usage.log | grep -q "Active assignments: 0"; then
    gone=$((gone + 1))
  else
    gone=0
  fi
  timeout 60 $COLAB download -s gpt2 /content/train.log logs/train.log < /dev/null > /dev/null 2>&1
  date > logs/last_check.log
  sleep 120
done
kill $CLIENT
echo "Colab session ended: $(date)" > logs/ended.log
