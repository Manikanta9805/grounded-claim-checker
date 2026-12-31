# Grounded claim checker

This project evaluates individual claims in an AI answer against a reference document. It returns evidence spans, verdicts, explanations, diagnostic checks, and a claim-level faithfulness ratio.

## Architecture

```text
Reference + answer
       │
       ├── Claim extraction (sentences and adversative clauses)
       ├── Evidence retrieval (BM25 + optional local sentence embeddings)
       ├── Explicit checks (numbers, negation, omitted conditions)
       ├── Optional NLI cross-encoder (entailment / contradiction / neutral)
       └── Claim findings + score + evidence offsets
```

The evaluator keeps claim extraction, retrieval, explicit checks, and semantic entailment as separate stages. This makes it possible to replace a stage without hiding where a result came from. BM25 always works without an external service. If Sentence-Transformers and a cached embedding model are available, hybrid retrieval can find likely evidence across paraphrases. The optional NLI backend scores each claim against retrieved context.

## Quick start

Python 3.11 or newer is required. The base version has no required third-party packages, **no API key is required by default**, and **there is no LLM judge by default**. Default evaluation runs locally with sentence/adversative claim extraction, BM25 retrieval (or optional cached local embeddings), explicit rule checks, and optional local NLI.

```powershell
python grounded_check.py --reference "Refunds are issued within 7 business days after approval." --answer "Refunds are issued within 7 business days."
```

For longer inputs:

```powershell
python grounded_check.py --reference-file policy.txt --answer-file response.txt
```

Add `--bm25-only` to force lexical evidence retrieval even when a local embedding checkpoint is installed.

The JSON result includes the closest evidence and offsets into the reference text. Verdicts are `supported`, `partially_supported`, `contradicted`, `unsupported`, or `inconclusive`. The faithfulness ratio is fully supported claims divided by all claims; partial, contradictory, unsupported, and inconclusive claims do not count as fully supported. An empty answer has a null score.

## Semantic retrieval and NLI

Install the optional local model runtime:

```powershell
python -m pip install -e ".[nli]"
```

Download the NLI checkpoint separately, review its license and model card, and pin the exact revision in your deployment process. The checker intentionally loads only local model files and will not download a checkpoint during evaluation. For example, with the Hugging Face CLI installed:

```powershell
hf download cross-encoder/nli-deberta-v3-base --revision d45b66c9c55bea4cfeca94c95d105a6dbfc78ab4 --local-dir models/nli-deberta-v3-base
```

Then run:

```powershell
python grounded_check.py --backend nli --model models/nli-deberta-v3-base --reference-file policy.txt --answer-file response.txt
```

The checkpoint is trained for NLI and returns contradiction, entailment, and neutral scores. The configured confidence thresholds are engineering defaults, not calibrated probabilities. They should be tuned against labeled examples from the target domain.

The default claim extractor (`--claim-extractor sentence`) is local and requires no API key. Only if you explicitly opt into `--claim-extractor llm` for compound answers is an API key required, using any OpenAI Chat Completions compatible endpoint:

```powershell
$env:GROUNDED_API_KEY = "your-key"
$env:GROUNDED_BASE_URL = "https://api.openai.com/v1"
$env:GROUNDED_MODEL = "your-model"
python grounded_check.py --claim-extractor llm --backend nli --model models/nli-deberta-v3-base --reference-file policy.txt --answer-file response.txt
```

The extractor asks for atomic claim spans copied from the answer and rejects returned text that is not present verbatim. API failures are surfaced; the checker does not silently fall back to sentence splitting. The answer is sent to the configured endpoint, so check its data retention and privacy terms before using this mode with sensitive answers.

## Examples and evaluation

```powershell
python examples.py
python -m unittest -v
python evaluate.py
```

`eval_cases.jsonl` (resolved relative to `evaluate.py`, or overridden with `--cases`) is a 28-case regression set covering single- and multi-claim answers, numbers, dates, time anchors, negation, omitted qualifiers, adversative clauses, paraphrase, and empty answers. Pass `--bm25-only` to force lexical retrieval or `--model <path>` to evaluate with a local NLI checkpoint. `evaluate.py` prints exact case match plus claim-level accuracy, per-verdict precision/recall, and a confusion matrix.

It is still only a compact smoke-test set; it is not enough to establish real-world quality. For deployment, expand it with representative cases and human-reviewed labels, including paraphrases, negation, numbers, conditions, compound sentences, long references, and adversarial wording. Track supported-claim precision and recall, contradiction detection, calibration, and disagreement with human reviewers by domain. Run the same set on every model or rule change and inspect regressions before release.

## Scope: faithfulness-only vs RAGAS

This tool computes **claim-level faithfulness only**: fully `supported` claims divided by all extracted claims (`partially_supported`, `contradicted`, `unsupported`, and `inconclusive` all count as `0` in the numerator). It does **not** implement the rest of the RAGAS metric suite (such as answer relevancy, context precision, or context recall) and does **not** use an LLM judge by default.

## Verdict policy and known limits

- `supported`: evidence entails the claim under NLI, or the rule backend finds near-exact factual wording with no detected conflicts.
- `partially_supported`: evidence supports the core statement but contains a detected qualification the answer omits.
- `contradicted`: evidence has a detected numeric or polarity conflict, or NLI confidently predicts contradiction.
- `unsupported`: retrieval found no relevant evidence, or the available evidence has too little overlap to support the claim.
- `inconclusive`: evidence is related but the available evaluator cannot establish entailment with sufficient confidence.

Claim extraction is sentence and adversative-clause based. It does not reliably split every compound sentence into atomic claims. Rule checks cover a limited set of explicit numeric, negation, and condition patterns. In BM25-only mode, a paraphrase may not be retrieved and can be labeled unsupported. Embeddings improve evidence retrieval but do not determine whether a claim is true. NLI models can misread domain-specific language, long or multi-sentence evidence, and subtle qualifications. Confidence values are not calibrated probabilities. Every result should retain its quoted evidence so a person can audit it.

For a production deployment, add a domain-specific claim extractor when the source answers contain dense compound statements, calibrate an NLI model on representative human labels, set acceptance/review thresholds from the cost of false support versus false rejection, retain privacy-safe traces, and route low-confidence or high-impact decisions to human review. Monitor quality over time and rerun the offline regression set after each model or policy change. If two topically close evidence passages lead to opposing NLI verdicts, the checker returns `inconclusive` and includes both spans.

## Research grounding

RAGAS defines faithfulness through claim identification and checking whether each claim is inferable from the provided context. RAGChecker separates claim extraction from claim entailment and uses modular metrics to diagnose retrieval and generation. NeMo Guardrails similarly checks generated claims against relevant retrieved chunks and warns that results depend on the checker quality. [RAGAS](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/), [RAGChecker](https://arxiv.org/abs/2408.08067), [NeMo fact-checking](https://docs.nvidia.com/nemo/guardrails/configure-guardrails/guardrail-catalog/fact-checking)

SNLI and MultiNLI are common training and evaluation resources for entailment, contradiction, and neutral classification. The chosen DeBERTa NLI model card documents these outputs and reports benchmark scores, but those scores do not guarantee performance on a policy domain. G-Eval and production evaluation guidance support maintaining labeled evaluation sets, checking regressions, and auditing judge behavior rather than assuming an evaluator is correct. [SNLI](https://nlp.stanford.edu/projects/snli/), [NLI checkpoint card](https://huggingface.co/cross-encoder/nli-deberta-v3-base), [G-Eval](https://aclanthology.org/2023.emnlp-main.153/), [offline and online evaluation](https://docs.langchain.com/langsmith/evaluation-types)
