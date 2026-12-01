# HyLaR reproduction

This implementation is in progress. Full training and the main benchmark
tables have not yet been reproduced. The training code currently provides the
SFT stage, distributed DePO updates and an export to Transformers format.

The paper and its released training script specify different RL settings. The
main recipe uses the values in the paper: latent clip bounds of 0.05, token and
latent KL coefficients of 0.01 and 0.005, and a maximum image area of
`4000 * 28 * 28` pixels. The released script instead sets the corresponding
values to 0.1, 0.05, 0.01 and `8096 * 28 * 28`. The implementation follows
the released code where the paper does not specify a detail, including its
optimizer, group filter fallback and response scoring. These differences must
be included when reporting results.

RL training accepts an audited, indexable dataset factory. Its manifest must
pin the source data, selected row indices, prompt processor, preprocessing code
and dependency lock. The loader must expose `fingerprint`, `row_count`,
`processor_fingerprint`, `preprocessing_fingerprint`, `audit_lock_fingerprint`
and `audit_transformers_version`; the trainer checks them before loading the
model. Rows contain `question`, `answer` and a single PIL image in `images`.
The training stream uses a seeded full-dataset `RandomSampler`, discards an
incomplete global batch and restores its position from the global cursor.

The judge first applies the released rule grader and sends unresolved answers to
the configured API model. The default is GPT-5; if it is explicitly unavailable,
the configured fallback is used and recorded. An OpenAI-compatible client can be
provided through `--judge-client-factory`; selecting a different judge model is
recorded as a replacement in the recipe. A checkpoint records the chosen
judge, recipe, model, optimizer and per-rank random states. The judge is an
external service, so an interrupted update retried from an earlier checkpoint
can obtain a different judgment; audit records should be retained when comparing
runs.

`python -m methods.hylar.train_rl --help` describes the distributed RL entry
point. It requires a completed SFT checkpoint, an audited dataset and API
credentials. Full training and the main benchmark tables remain to be completed.

After preparing audited dataset readers and measuring stable evaluation batch
sizes, run all stages with `python -m methods.hylar.reproduce --config run.toml
--output OUTPUT`. The TOML file pins the data sources, their fingerprints, the
reader factories, the judge and the measured batch size for every task in the
selected suite. For example, the configuration shape for 3B is:

```toml
size = "3b"
gpus = 8

[sft]
data = "SFT_DATA_SOURCE"
dataset_factory = "my_reader:load_sft"
dataset_fingerprint = "SFT_MANIFEST_SHA256"

[rl]
data = "RL_DATA_SOURCE"
dataset_factory = "my_reader:load_rl"
dataset_fingerprint = "RL_AUDIT_SHA256"
row_count = 49664
judge_model = "gpt-5"

[evaluation.latent_steps]
sft = 16
rl = 32

[evaluation.batch_sizes]
vstar_bench = 16
tlr_hrbench4k_local = 16
tlr_hrbench8k_local = 16
mmvp = 16
mmstar = 16
seedbench_2_plus = 16
```

To run both model sizes with one command, put a complete configuration like the
one above under `[models.3b]`, `[models.3b.sft]`, `[models.3b.rl]`,
`[models.3b.evaluation.latent_steps]` and `[models.3b.evaluation.batch_sizes]`.
Add the corresponding `[models.7b]` tables, with `size = "7b"` and the full
7B benchmark list from `recipes/benchmarks.toml`. Use the same command with
this combined file; it validates both configurations first, then runs 3B and
7B sequentially in separate output directories. A single-model file remains
supported.

Replace the example batch sizes with the fastest stable settings measured on
the target hardware, and set API credentials in the environment. The readers
must be importable through `PYTHONPATH`. Optional SFT `base` and `vision`
entries select local snapshots; optional RL `judge_client_factory` and
`fallback_model` select the API client and fallback. SGLang batch-invariant
inference is enabled by default; `deterministic = false` in `[evaluation]`
disables it. An optional `dataset_loader_factory = "module:function"` in
`[evaluation]` supplies an in-memory replacement for `datasets.load_dataset`;
its loader must expose a SHA-256 `fingerprint` and a `provenance` mapping of
dataset identifiers to manifest hashes. The runner records and compares these
identities across evaluation tasks and checkpoints. For encoded media that is
not typed as an image by the dataset library, the loader can expose a
`media_columns` mapping; those columns are removed from result documents while
remaining available to model inference.
The optional `latent_steps` table selects the inference budget for each stage;
omitted entries default to 32, as in the released evaluation script. The paper
associates the reported SFT V* score of 80.63 with 16 inference steps, while
its released script uses 32. The paper also describes an SFT model trained
with 16 steps in that discussion, whereas its main SFT hyperparameter table
specifies 8. The example records the inference-budget difference but does not
resolve the ambiguity about which SFT checkpoint produced the main score.
The output directory
stores configuration and source fingerprints, checkpoints and evaluation
results. A repeated command resumes completed stages only after checking their
fingerprints; an interrupted training stage resumes its latest complete
checkpoint. If execution stops after publishing the final RL export but before
recording it, the export requires manual verification.

Reasoning-prompt variants cover V*, HRBench, MMStar, MMVP,
SEED-Bench-2-Plus, BLINK and HallusionBench. These provisional prompts and
local answer parsers are not the authors' unpublished evaluation data or
their API judge. HallusionBench counts an unparseable yes/no answer as wrong.
