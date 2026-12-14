# Nepali GPT-2 for question answering

A GPT-2 small model (110M parameters) trained from scratch on Nepali text with an
akshara-aware BPE tokenizer, then fine-tuned to answer questions in Nepali.

| | |
|---|---|
| Architecture | GPT-2 small: 12 layers, 12 heads, 768 dimensions, 1,024-token context |
| Tokenizer | [akshara-aware BPE](https://github.com/bibekgyawali2/nepali-bpe-tokenizer), 32,000 tokens |
| Tokenizer paper | [Marginal-Utility Akshara Inventories for Nepali BPE under a Fixed Vocabulary Budget](https://www.researchgate.net/publication/419254966_Marginal-Utility_Akshara_Inventories_for_Nepali_BPE_under_a_Fixed_Vocabulary_Budget) |
| Pretraining data | [IRIIS-RESEARCH/Nepali-Text-Corpus](https://huggingface.co/datasets/IRIIS-RESEARCH/Nepali-Text-Corpus) |
| Fine-tuning data | 85,828 Nepali question-answer pairs |
| Fine-tuned model | [saurav2245/nepali-gpt2-qa](https://huggingface.co/saurav2245/nepali-gpt2-qa) on Hugging Face |

## Loss

Both stages use **cross-entropy loss** on the next token (natural log, lower is better).
Pretraining scores every token. Fine-tuning scores only the answer tokens, not the question.

### Pretraining

| | Start | End (step 20,000) |
|---|---|---|
| Training loss | 9.921 (step 10) | 2.744 |
| Validation loss | 5.169 (step 500, first measurement) | 2.938 |

Training loss is from a single batch, so it varies from step to step. Validation loss is
measured on articles held out from training.

### Fine-tuning

Average loss per answer token on 1,000 question-answer pairs held out from training:

| Fine-tuning step | Validation loss |
|---|---|
| 0 (before fine-tuning) | 4.533 |
| 500 | 3.173 |
| 1,000 | 3.030 |
| 2,000 | 2.877 |
| 3,000 | 2.820 |
| 4,000 | 2.774 |
| 5,000 | 2.728 |
| 6,000 | 2.744 |
| 7,000 | 2.736 |
| 8,049 (end) | 2.732 |

The fine-tuning loss is probably a little optimistic: two of the datasets are different
translations of the same English questions, so some held-out questions have a close match in
the training data. Pretraining and fine-tuning losses are measured on different text, so they
cannot be compared with each other.

## Example answers

These come from a test of 16 questions (temperature 0.3, top-50 sampling, repetition
penalty 1.15, seed 0). They were picked to show both what works and what does not.

### What works: general explanations and advice

> **प्रश्न:** स्वस्थ रहन के गर्नुपर्छ?
> **उत्तर:** सन्तुलित आहार खाने, नियमित व्यायाम गर्ने र प्रशस्त पानी पिउने जस्ता स्वस्थ बानीहरू अपनाउनुपर्छ।

> **प्रश्न:** तनाव कम गर्ने उपायहरू के के हुन्?
> **उत्तर:** तनाव कम गर्ने उपायहरू निम्नानुसार छन्:
> 1. नियमित व्यायाम गर्नुहोस्।
> 2. पर्याप्त सुत्नुहोस्।
> 3. गहिरो सास फेर्न वा योग जस्ता विश्राम प्रविधिहरू अभ्यास गर्नुहोस्।
> 4. आफ्नो दिमाग सफा राख्नुहोस् र आराम गर्न समय दिनुहोस्।
> 5. पर्याप्त सुत्नुहोस्।

> **प्रश्न:** इन्टरनेटका फाइदाहरू के के हुन्?
> **उत्तर:** इन्टरनेटका फाइदाहरूमा उच्च स्तरको सञ्चार, छिटो जानकारी पहुँच र विभिन्न संस्कृतिहरूको बारेमा सिक्ने क्षमता समावेश छ। यसले मानिसहरूलाई अरूसँग कुराकानी गर्न, विचारहरू साझा गर्न र उनीहरूको आफ्नै घरको आरामबाट जानकारी पहुँच गर्न अनुमति दिन्छ। थप रूपमा, इन्टरनेटले व्यवसायहरूलाई ग्राहकहरूसँग अन्तरक्रिया गर्न, ग्राहक सेवा सुधार गर्न र लागत घटाउन सक्षम बनाउँछ।

### What does not work reliably: facts and arithmetic

| Question | Answer | |
|---|---|---|
| जापानको राजधानी कुन शहर हो? | टोकियो | correct |
| भारतको राजधानी के हो? | नयाँ दिल्ली | correct |
| नेपालको राजधानी कुन हो? | राजधानी सहर | wrong |
| नेपालको सबैभन्दा अग्लो हिमाल कुन हो? | नेपाल | wrong |
| नेपालको राष्ट्रिय जनावर के हो? | नेपालको राष्ट्रिय जनावर कुकुर हो। | wrong |
| गौतम बुद्धको जन्म कहाँ भएको थियो? | यो जानकारी दिइएको खण्डमा उपलब्ध छैन। | no answer |
| दुई र तीन जोड्दा कति हुन्छ? | दुई र तीन जोड्दा 3 हुन्छ। | wrong |

## Limitations

- Do not rely on it for facts, numbers, or medical, legal or other important advice.
- Fluent answers can still contain mistakes.
- It answers one question at a time and does not remember a conversation.

## Files

| Folder or file | What is in it |
|---|---|
| `model.py` | the GPT-2 model, used by every script |
| `nepbpe/`, `tokenizer/` | the tokenizer code and its vocabulary |
| `training/` | prepare the pretraining text and train from scratch |
| `finetune/` | fine-tune on question-answer pairs |
| `inference/` | `ask.py` answers questions, `generate.py` continues a text |
| `colab/` | scripts used to run the training on Google Colab |
| `samples/` | example outputs |

Run every command from the main project folder.

## Usage

The commands below need the code from this repository.


```bash
pip install torch numpy regex huggingface_hub
hf download saurav2245/nepali-gpt2-qa nepali_qa.pt --local-dir .
MODEL_PATH=nepali_qa.pt python inference/ask.py "स्वस्थ रहन के गर्नुपर्छ?"
```

`inference/ask.py` samples its answers, so they can differ from the examples above.

## Training

```bash
pip install pyarrow huggingface_hub
python training/prepare_data.py   # download and tokenize the pretraining text
python training/train.py --out out   # pretraining: 20,000 steps
python finetune/finetune.py --ckpt out/model.pt --out out/nepali_qa.pt
```

Both stages were run on one NVIDIA L4 GPU on Google Colab. Fine-tuning runs for 3 epochs
(8,049 steps, batch size 32, learning rate 1e-4) and takes about 20 minutes. On a 6 GB GPU,
add `--piece 4`. Before fine-tuning, download the datasets below into `qa_data/`; the file
names are listed in `finetune/finetune.py`.

## Fine-tuning datasets

| Dataset | Pairs used | Licence |
|---|---|---|
| [Saugatkafley/alpaca-nepali-sft](https://huggingface.co/datasets/Saugatkafley/alpaca-nepali-sft) | 48,220 | not stated |
| [chhatramani/nepali_instruction_dataset_alpaca](https://huggingface.co/datasets/chhatramani/nepali_instruction_dataset_alpaca) | 28,777 | CC BY 4.0 |
| [dineshkarki/textbooks-qa-nepali](https://huggingface.co/datasets/dineshkarki/textbooks-qa-nepali) | 5,107 | Apache 2.0 |
| [iwasbinod/QA_nepali_5000_pairs_syn](https://huggingface.co/datasets/iwasbinod/QA_nepali_5000_pairs_syn) | 4,966 | MIT |
| [iwasbinod/nepali-qa-dataset-high-quaity-s-1k](https://huggingface.co/datasets/iwasbinod/nepali-qa-dataset-high-quaity-s-1k) | 1,000 | MIT |

Counts are before 1,242 pairs that were too long were removed and 1,000 were held out for
validation. The original Stanford Alpaca data is licensed for non-commercial use only
(CC BY-NC 4.0), so check the licences before any commercial use.
