"""Runs on Colab. Gets the data, waits for Google Drive, copies the trained model,
fine-tunes it and asks it some questions. colab_keeper.py then saves the result to
Drive (in the folder named in DRIVE_DIR) and turns the GPU off."""
import subprocess

open("/content/DRIVE_DIR", "w").write("/content/drive/MyDrive/nepali-gpt2-qa")
subprocess.Popen(["bash", "-c", """
mkdir -p out qa_data
H=https://huggingface.co/datasets
get() { curl -sfL --retry 5 -o "qa_data/$1" "$H/$2" || echo "download failed: $1"; }
get alpaca_28k.parquet chhatramani/nepali_instruction_dataset_alpaca/resolve/main/data/train-00000-of-00001.parquet
get alpaca_52k.parquet Saugatkafley/alpaca-nepali-sft/resolve/main/data/train-00000-of-00001.parquet
get textbooks.parquet dineshkarki/textbooks-qa-nepali/resolve/main/data/train-00000-of-00001.parquet
get qa_5000.jsonl iwasbinod/QA_nepali_5000_pairs_syn/resolve/main/nepali_extractive_qa_train_5000_v2.jsonl
get qa_1k.jsonl iwasbinod/nepali-qa-dataset-high-quaity-s-1k/resolve/main/nepali_qa_dataset----high%20q-1k.jsonl
echo "data ready, waiting for Drive"
until [ -s drive/MyDrive/nepali-gpt2/model.pt ]; do sleep 5; done
until cp drive/MyDrive/nepali-gpt2/model.pt model.pt; do sleep 10; done
mkdir -p drive/MyDrive/nepali-gpt2-qa
python -u finetune/finetune.py --ckpt model.pt --max-steps 60 --out /tmp/test.pt || { echo "TEST FAILED"; touch RUN_ENDED; exit; }
echo "TEST OK, starting the real run"
python -u finetune/finetune.py --ckpt model.pt --out out/nepali_qa.pt || echo "FINETUNING FAILED"
python -u inference/ask.py "नेपालको राजधानी कुन हो?" "नेपालको सबैभन्दा अग्लो हिमाल कुन हो?" "स्वस्थ रहन के गर्नुपर्छ?" "कम्प्युटर भनेको के हो?" "पानी किन महत्त्वपूर्ण छ?" "सूर्य किन तातो हुन्छ?" "गौतम बुद्धको जन्म कहाँ भएको थियो?" "विद्यार्थीले परीक्षाको तयारी कसरी गर्ने?" "लोकतन्त्र भनेको के हो?" "दुई र तीन जोड्दा कति हुन्छ?"
cp model.py inference/ask.py out/ && cp -r nepbpe tokenizer drive/MyDrive/nepali-gpt2-qa/
touch RUN_ENDED
"""], cwd="/content", start_new_session=True, stdout=open("/content/train.log", "w"), stderr=subprocess.STDOUT)
print("finetune job started")
