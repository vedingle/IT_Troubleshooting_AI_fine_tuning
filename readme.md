# IT Troubleshooting Assistant --- Fine-Tuning Qwen3-1.7B with LoRA

An experimental IT troubleshooting assistant built by fine-tuning the
**Qwen3-1.7B** language model on structured IT support examples. The
project explores preparing a domain-specific dataset, applying
parameter-efficient fine-tuning (LoRA), and running inference with the
trained adapter.

> **Project status:** Prototype / learning project. The model can
> generate troubleshooting suggestions, but its answers may be brief or
> incomplete. It has not been validated for production IT support.

## Project goals

-   Adapt a pretrained language model to IT troubleshooting questions.
-   Prepare structured examples containing an issue description and a
    suggested resolution.
-   Fine-tune the model using LoRA rather than updating all base-model
    parameters.
-   Save and reload the adapter for local inference.
-   Evaluate generated answers on different IT issue categories.

## Model and tools

  Component                 Used in this project
  ------------------------- -----------------------------------------------
  Base model                Qwen3-1.7B
  Fine-tuning method        LoRA (PEFT)
  Model framework           Hugging Face Transformers
  Dataset tooling           Hugging Face Datasets
  GPU                       NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB VRAM
  Deep learning framework   PyTorch with CUDA
  Inference                 Transformers + PEFT

**Note:** This project uses LoRA. Do not describe it as QLoRA unless
4-bit quantization was enabled during training.

## Dataset

The source dataset contains **10,500 IT troubleshooting records**. The
original train/validation/test split was:

  Split             Records
  ------------ ------------
  Training            8,400
  Validation          1,050
  Testing             1,050
  **Total**      **10,500**

The training examples use three fields:

-   `instruction`: the task instruction.
-   `input_text`: the IT issue context, including category, issue,
    symptoms, and severity.
-   `output_text`: a suggested troubleshooting response.

Example:

``` json
{
  "instruction": "troubleshoot the following IT issues",
  "input_text": "Category: Network\nIssue: Ethernet cable not detected\nSymptoms: No connection via wired network\nSeverity: Medium",
  "output_text": "Check cable connection, update network drivers"
}
```

**Training-run note:** One notebook run reported 522 examples in the
dataset loaded for training. This is fewer than the 8,400 records in the
original training split, so confirm whether a subset or filtered file
was used before reporting the exact number of examples used in the final
training run.

## Fine-tuning workflow

1.  Inspect and preprocess the IT troubleshooting dataset.
2.  Split the source data into training, validation, and test sets.
3.  Convert the training examples into JSONL records with `instruction`,
    `input_text`, and `output_text`.
4.  Load the records with Hugging Face Datasets.
5.  Load the Qwen3-1.7B tokenizer and pretrained model.
6.  Configure LoRA using PEFT and fine-tune the adapter.
7.  Save the adapter and load it alongside the base model for inference.
8.  Test the model with IT issues that were not used as training
    prompts.

The LoRA adapter stores the trained low-rank updates; it is not a
standalone copy of the full base model. The base model is loaded when
the adapter is used for inference.

## Example inference

The inference function accepts an issue category, issue description,
symptoms, and severity. It formats these details as a chat prompt,
generates tokens, and decodes the model's response.

Example test:

``` python
answer = ask_model(
    category="Cloud Computing",
    issue="Azure VM connection timeout",
    symptoms="Unable to connect to Azure VM",
    severity="High"
)

print(answer)
```

A sample response observed during development was:

``` text
Check network connectivity, verify VM status, review Azure logs.
```

The output is relevant but brief. This reflects the short target answers
in the training examples and is a current limitation of the prototype. A
more comprehensive assistant would require higher-quality, more detailed
training targets and systematic evaluation.

## Repository structure

Example structure (adjust filenames to match the files you publish):

``` text
IT-troubleshooting-fine-tuning/
├── data/
│   └── trainin_new_data.jsonl
├── notebooks/
│   └── fine_tuning.ipynb
├── Qwen_lora_adpater/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
└── README.md
```

Do not commit private data, large model files, credentials, or generated
files unless you intend to publish them. Consider using Git LFS or a
model hosting repository for large artifacts.

## Current limitations and future improvements

-   Training targets are short, so generated troubleshooting answers can
    lack detail.
-   The model needs broader evaluation on held-out examples across IT
    categories.
-   Troubleshooting recommendations should be reviewed for technical
    accuracy and safety.
-   Future work could include improving answer quality, applying
    answer-only loss during supervised fine-tuning, comparing base and
    fine-tuned model outputs, and exporting the model for local serving.

## Running the project

The notebook contains the data preparation, fine-tuning, adapter saving,
and inference steps. To reproduce the work:

1.  Set up a compatible Python environment.
2.  Install the dependencies used by the notebook.
3.  Make the dataset available at the path expected by the notebook.
4.  Run the notebook cells in order.

GPU training requirements depend on the installed PyTorch, CUDA,
Transformers, PEFT, and quantization-library versions. Check package
compatibility for your operating system and hardware before reproducing
the training run.

## Disclaimer

This is an educational prototype, not a production-grade IT support
system. Verify generated commands and recommendations before applying
them to real systems. Do not use the model as the sole basis for
security, data-loss, or infrastructure-impacting decisions.
