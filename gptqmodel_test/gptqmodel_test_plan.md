# GPTQModel AWQ test plan

Goal: decide whether GPTQModel can replace AutoAWQ in `docs/quantization.md`.

Lists taken on 2026-12-27 from the converter on the `awq` branch and from
GPTQModel 7.15.0 (`MODEL_MAP`). A GPTQModel class only means the family is
registered there, not that AWQ quantization of it has been tested.

"Own code" means GPTQModel ships its own implementation of the family. This is
where the tensor renaming seen with Qwen2 comes from, so treat it as a risk.

## Scope

All 29 families that both CT2 converts and GPTQModel registers. They are split by
whether the CT2 converter accepts AWQ checkpoints for them today.

## A. CT2 converts AWQ checkpoints (7 families)

| Family | GPTQModel class | Own code | Test model | gemm CPU | gemv convert | CUDA gemm / gemv |
|---|---|---|---|---|---|---|
| Qwen2 | Qwen2QModel | yes | Qwen/Qwen2.5-0.5B-Instruct | Fails as saved; passes with names restored | Passes with names restored | Not run |
| Qwen3 | Qwen3QModel | yes | Qwen/Qwen3-0.6B | Fails as saved; passes with names restored | Not run | Not run |
| Llama | LlamaQModel | yes | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Fails as saved; passes with names restored | Not run | Not run |
| Mistral | LlamaQModel | yes | To choose | Not run | Not run | Not run |
| Phi-3 | Phi3QModel | yes | microsoft/Phi-3-mini-4k-instruct | Not run | Not run | Not run |
| Gemma 3 | Gemma3ForConditionalGenerationGPTQ | yes | jordimas/gemma-3-1b-it | Not run | Not run | Not run |
| Gemma 4 | Gemma4ForConditionalGenerationGPTQ | yes | To choose | Not run | Not run | Not run |

## B. CT2 does not convert AWQ checkpoints yet (22 families)

The first test is that conversion of a GPTQModel AWQ checkpoint stops with a
clear error. Writing a model without its weights, or ignoring the quantization,
is a failure. Where AWQ support is wanted, add it to the converter and then run
the same tests as in A.

| Family | GPTQModel class | Own code | Test model | Result |
|---|---|---|---|---|
| BART | BartQModel | yes | facebook/bart-base | Not run |
| Marian | MarianQModel | no | Helsinki-NLP/opus-mt-en-ca | Not run |
| MBART | MBartQModel | no | To choose | Not run |
| Pegasus | PegasusQModel | no | To choose | Not run |
| OPT | OptQModel | yes | facebook/opt-125m | Not run |
| GPTBigCode | GptBigCodeQModel | yes | bigcode/tiny_starcoder_py | Not run |
| GPT-2 | GPT2QModel | yes | openai-community/gpt2 | Not run |
| GPT-J | GptJQModel | yes | To choose | Not run |
| CodeGen | CodeGenQModel | yes | Salesforce/codegen-350M-mono | Not run |
| GPT-NeoX | GPTNeoXQModel | yes | EleutherAI/pythia-160m | Not run |
| Whisper | WhisperDecoderQModel | yes | openai/whisper-tiny | Not run |
| BLOOM | BloomQModel | yes | bigscience/bloom-560m | Not run |
| MPT | MptQModel | yes | To choose | Not run |
| Gemma | LlamaQModel | yes | To choose | Not run |
| Gemma 2 | Gemma2QModel | yes | To choose | Not run |
| Qwen3.5 | Qwen3_5QModel | yes | To choose | Not run |
| Phi | PhiQModel | yes | microsoft/phi-2 | Not run |
| Falcon | FalconQModel | yes | To choose | Not run |
| BERT | BertDecoderQModel | no | To choose | Not run |
| XLM-RoBERTa | XLMRobertaDecoderQModel | no | To choose | Not run |
| RoBERTa | RobertaDecoderQModel | yes | To choose | Not run |
| CamemBERT | CamembertDecoderQModel | no | To choose | Not run |

Notes:

- Test model names not yet run are unverified: check that they exist, their size
  and access requirements, and that the layer sizes work with group size 128.
- GPTQModel's BERT, XLM-RoBERTa, RoBERTa and CamemBERT classes are decoder
  variants, while CT2 converts these families as encoders. They may not apply.
- CT2 families that GPTQModel does not register are out of scope: M2M100,
  Wav2Vec2, Wav2Vec2-BERT, T5, mT5, UMT5, MixFormerSequential, RW, DistilBERT,
  T5Gemma and T5Gemma 2.

## Conversion pipeline

Every test model in A and B is quantized to AWQ with GPTQModel and then converted to
CT2, once as `gemm` and once as `gemv`. Run from the repository root:

```bash
E=build/gptq-e2e
P=$E/venv/bin/python
S=gptqmodel_test
export LD_LIBRARY_PATH=$PWD/build/dolly:$PWD/build/dolly/local/lib

name=qwen3                 # family
repo=Qwen/Qwen3-0.6B       # test model from the table

$P -c 'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])' \
    $repo $E/$name/source
for fmt in gemm gemv; do
    # 1. Hugging Face -> AWQ
    $P $S/quantize.py $E/$name/source $E/$name/awq-$fmt $fmt
    # 2. AWQ -> CT2 (do not pass --quantization)
    $P $S/convert.py --model $E/$name/awq-$fmt --output_dir $E/$name/ct2-$fmt \
        2>&1 | tee $E/$name/convert-$fmt.log
done
```

A conversion that exits with status 0 is not enough: check the log for
`MISSING` and `UNEXPECTED` weights.

On this machine's CPU, Qwen2.5-0.5B took roughly 10 minutes to quantize per
format. Larger models will take longer. Gated models need Hugging Face access.

## Steps per family

Scripts are in `gptqmodel_test/`. Checkpoints and environments go in `build/gptq-e2e/`. `rename.py` only knows the
Qwen2 names, so check the saved names for each new family.

1. Quantize with `quantize.py` (4-bit, group size 128, zero points), `gemm` and `gemv`.
2. Compare tensor names in the source and quantized checkpoints.
3. Convert the checkpoint as saved. Check the load report for missing and unexpected weights.
4. If names differ, restore them with `rename.py` and convert again.
5. CPU, `gemm` only: run `compare.py`.
6. CUDA, `gemm` and `gemv`: run `run_gpu.sh`.

## Translation evaluation

English to Catalan on the first 200 sentences of FLORES-200 devtest, comparing
BLEU and generated tokens per second across the unquantized model, GPTQModel
AWQ, CT2 AWQ and CT2 INT8. The data is copied to `gptqmodel_test/flores200/`.

`translate.py` runs one engine per process and `results.py` rewrites
`gptqmodel_test_plan_results.html`. Run `results.py` after each evaluation.

## Running on a CUDA machine

Nothing has been run on CUDA yet. Build CTranslate2 with `WITH_CUDA=ON`, install
the Python package, then run from the repository root:

```bash
pip install 'torch>=2.15' gptqmodel==7.15.0 'transformers>=5.26' accelerate sacrebleu
gptqmodel_test/run_gpu.sh /path/to/work                                     # Qwen3-0.6B, with translation
gptqmodel_test/run_gpu.sh /path/to/work Qwen/Qwen2.5-0.5B-Instruct
gptqmodel_test/run_gpu.sh /path/to/work TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

It checks `gemm` and `gemv`. Translation results go to
`gptqmodel_test/results_cuda/` and `gptqmodel_test_plan_results_cuda.html`.

## Pass criteria (proposed)

- The checkpoint converts as saved, with no missing weights other than `qzeros_format`.
- CPU: KL against GPTQModel with emulated INT8 activations is at most 0.05 nats/token
  (measured: Qwen2.5 0.012 and Qwen3 0.011 on 79 tokens, TinyLlama 0.009 on 98).
- CUDA: KL against GPTQModel on the same checkpoint is at most 0.05 nats/token.

## Known problems

- `gptqmodel` must be imported before conversion (`convert.py` does this).
- Saved module names differ from Transformers, and the converter does not stop on missing weights.
- The experimental CPU path needs FP32 AWQ tensors, so BF16 checkpoints must be cast.
- Not yet checked: whether older GPTQModel releases, such as 7.6.0, save the original names.
