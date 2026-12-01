# Reproducing LVR, LUT and HyLaR

The base checkpoints already have full-suite measurements. Use those predictions and the released LVR-7B evaluation as controls. The full 7B LVR-SFT run and its three decoding budgets are recorded in the [final checkpoint results](../README.md#lvr-7b-after-2500-training-steps). LUT preparation and HyLaR reference checks can proceed independently. [Measured baselines and evaluation protocols](../README.md#benchmark-results)

## LVR

The main comparisons use the standard LVR model and fixed decoding budgets of 4, 8 and 16 latent steps.

1. **Table 1.** Compare the locally trained 7B LVR-SFT checkpoint with Qwen2.5-VL-7B and the released LVR-7B weights. The full suite includes V*, its two subsets, MMVP and the five BLINK tasks. [7B results](../README.md#lvr-7b-after-2500-training-steps) · [Paper Table 1](https://arxiv.org/html/2509.24251v2#S4.T1)
2. **Table 2.** Compare the local 3B SFT and 1,500-update GRPO checkpoints. The suite includes V*, MMVP, BLINK IQ-Test and BLINK Jigsaw. [3B GRPO results](#full-pool-3b-grpo-results) · [Paper Table 2](https://arxiv.org/html/2509.24251v2#S4.T2)

### Run one 3B latent GRPO update

Use a local LVR 3B SFT checkpoint with its processor and weights. The measured run used the independent step-2,500 checkpoint identified by its two shard hashes in the [3B results](../README.md#independent-3b-checkpoint). Download `lvr_data/virl39k.json` from the LVR annotations and extract the ViRL image archive so that `--images` contains the `ViRL39K/` directory. The command checks the annotation digest and selects the first four single-image rows with A–D answer labels. [LVR annotations](https://drive.google.com/file/d/1RUbKMQU3H7u8iWDqpDv8aiYDMlUaDIlE/view) · [ViRL image revision](https://huggingface.co/datasets/TIGER-Lab/ViRL39K/tree/812ec617dea4bc8a4e751663b88e4ebb7de4d00e)

```sh
uv run --frozen --extra train --extra eval -m methods.lvr.grpo_pilot --checkpoint runs/lvr-3b-sft/model --annotations data/lvr/lvr_data/virl39k.json --images data/lvr/images --output runs/lvr-grpo-pilot.json
```

The pilot samples eight responses per prompt at temperature 0.9, with eight latent steps and a 64-token completion cap. It scores the exact answer letter and the latent-span/answer format independently. The policy forward pass reuses the hidden vectors recorded during generation and scores only discrete actions. At update one the old policy and KL reference both equal the starting SFT model. The single AdamW update uses a constant learning rate of 1e-5, zero weight decay and gradient clipping at 1. Only the language model is updated. The JSON report contains the sampled responses, both rewards and the change in their log probabilities. The updated weights stay in memory for that comparison.


On one A100 80 GB, each of two runs with seed 42 produced the same 32 responses and rewards. All responses used eight latent inputs and earned the format reward. Eight earned the accuracy reward (4, 2, 0 and 2 per question). The unclipped gradient norm was 4.007. Mean absolute change in the sampled discrete actions’ log probabilities after the update was 0.323, averaging first within each response. Before the update, the mean and maximum absolute differences between cached rollout and full-sequence replay were 0.0022 and 0.083 in BF16. The measured update, including image preparation, sampling, replay and backward, took 9.0 seconds and peak allocated GPU memory was 48.5 GiB. These measurements cover four selected prompts and one optimizer update.

### Calibrate multi-step 3B latent GRPO

The calibration uses the same SFT weights, 0.9 temperature and eight generations per question. Each update consumes two single-image A–D questions and two single-image questions with plain numeric answers. The two pools are shuffled independently in sequence with Python seed 42. Numeric scoring compares exact rational values, so `0.5` and `1/2` receive the same accuracy reward. The 64-token completion cap, constant learning rate, strict answer extraction and four prompts per update define this calibration.

The policy samples fresh trajectories at every update. The reference starts from the original SFT checkpoint and stays frozen. Both policies use the recorded latent vectors and the same frozen visual features during replay. The optimizer takes one step per freshly sampled batch. The old policy therefore matches the current policy at the start of each update. The sampled KL estimate is averaged over discrete token actions within each response and then across responses, with coefficient 0.04 in the objective. The calibration also reports the exact forward KL over the vocabulary at these same replayed prefixes.

```sh
uv run --frozen --extra train --extra eval -m methods.lvr.grpo_calibration --checkpoint runs/lvr-3b-sft/model --annotations data/lvr/lvr_data/virl39k.json --images data/lvr/images --output runs/lvr-3b-calibration --steps 6 --save-at 3
```

To repeat updates 4–6 from a saved state, use the same command with `--resume runs/lvr-3b-calibration/checkpoint-3` and a fresh `--output` directory. The checkpoint includes the policy and processor, AdamW state, step, CPU and GPU RNG states, and digests of the SFT input files and selected images. The reference is reloaded from `--checkpoint`. Each invocation writes one record per completed update to `updates.jsonl`. Set `--learning-rate 5e-6` and use a fresh output to run the matched control with the learning rate in the released 3B launcher. The paper specifies 1e-5. [Author launcher](https://github.com/VincentLeebang/lvr/blob/637a9f7e17e865b1372b65f182197fbc4a5a1449/scripts/finetune_lvr_stage2_3b.sh) · [LVR experiment settings](https://arxiv.org/html/2509.24251v2#S4)

To extend a completed six-step run at 5e-6 through update 1,500, pass its final checkpoint and the same SFT reference, data and learning rate:

```sh
uv run --frozen --extra train --extra eval -m methods.lvr.grpo_calibration \
  --checkpoint runs/lvr-3b-sft/model --annotations data/lvr/lvr_data/virl39k.json \
  --images data/lvr/images --learning-rate 5e-6 --steps 1500 \
  --resume runs/lvr-3b-calibration-5e-6/checkpoint-6 --output runs/lvr-3b-grpo-1500 \
  --save-at 12 --save-every 100
```

The first update is 7. The trainer verifies the previous plan's complete sequence of question IDs and image hashes against the start of the extended plan. It saves at global updates 12, 100, 200 and each subsequent multiple of 100, including 1,500. After an interruption, use the highest completed `checkpoint-N` as `--resume`, choose a fresh output directory and keep the target at 1,500. The next update is N + 1. Checkpoints appear under their final name only after the policy, processor and training state have been written. This extension retains the two answer types and the 64-token cap of the six-step run. For replay sequences of at least 1,024 tokens, the trainer recomputes decoder-layer activations during backward. This keeps high-resolution image inputs, the group size and the sampling sequence intact.

Across six updates, each run trained on the same 24 distinct questions and images. The 192 responses comprise 96 letter answers and 96 numeric answers. Accuracy and format below are training rewards. The last column sums forward KL over the entire discrete vocabulary at the final update’s sampled prefixes.

| Learning rate | Correct letters / 96 | Correct numbers / 96 | Full format / 192 | Full format at step 6 / 32 | Sampled KL at step 6 | Conditional KL at step 6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-5 | 43 | 18 | 94 | 0 | 1.7828 | 2.0056 |
| 5e-6 | 44 | 25 | 174 | 28 | 0.0173 | 0.0116 |

After restarting the 1e-5 run at step 3, all 96 subsequent responses and their rewards matched the uninterrupted run. All 824 final policy tensors and 1,302 optimizer tensors matched byte for byte, as did the CPU and GPU RNG states.

On one A100 80 GB, mean update times were 11.9 s at 1e-5 and 12.0 s at 5e-6. At these batch and length settings, 1,500 updates would take approximately 4.9–5.0 GPU hours for rollouts, replay, backward and optimizer steps. Post-update diagnostic replay is timed separately. A checkpoint occupied about 38 GiB and took 95–238 seconds to save. Longer responses and the remaining ViRL answer types require a separate throughput measurement.

### Results after 1,500 GRPO updates

The run continued the six-update 5e-6 checkpoint on one A100 80 GB. An image at update 21 exhausted GPU memory during policy replay. After enabling activation recomputation for long replays, the run restored update 12. Responses, rewards, gradient norms and KL metrics for updates 13 through 20 matched the first attempt. The resumed run reached 1,500, and its final checkpoint contained readable model weights, the two RNG states and all 434 AdamW states at step 1,500. The measured continuation took about 6.1 GPU hours including saves, diagnostics and repeated updates.

The local SFT and GRPO checkpoints answered the same questions with greedy decoding and a 512-token cap. The step-100 checkpoint was evaluated with eight latent steps. LMMS-Eval logged 982 predictions per evaluation, including the two V* subsets. Metrics are percentages. MMVP pair accuracy requires both answers in the pair to be correct.

| Metric | SFT 4 | GRPO-1500 4 | SFT 8 | GRPO-100 8 | GRPO-1500 8 | SFT 16 | GRPO-1500 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V* overall | 68.59 | 66.49 | 69.11 | 73.30 | 67.02 | 69.63 | 67.02 |
| V* Direct Attributes | 74.78 | 73.04 | 74.78 | 78.26 | 72.17 | 76.52 | 71.30 |
| V* Relative Position | 60.53 | 59.21 | 59.21 | 64.47 | 59.21 | 59.21 | 60.53 |
| MMVP questions | 64.67 | 63.67 | 65.33 | 64.67 | 63.33 | 65.00 | 63.67 |
| MMVP pairs | 33.33 | 31.33 | 34.67 | 33.33 | 31.33 | 36.00 | 31.33 |
| BLINK IQ-Test | 30.00 | 3.33 | 31.33 | 27.33 | 3.33 | 29.33 | 3.33 |
| BLINK Jigsaw | 52.67 | 46.67 | 52.67 | 50.00 | 48.00 | 52.67 | 50.00 |

At eight latent steps, the step-100 checkpoint solved 14 V* questions missed by SFT and missed six that SFT solved. It produced an answer letter on all 150 IQ-Test questions. The step-1,500 checkpoint produced 139, 138 and 139 empty IQ-Test responses at 4, 8 and 16 latent steps, respectively. Every empty response reached the 512-token cap. A token trace on the first failing IQ-Test question at eight latent steps reproduced the empty response. Its 512 tokens comprised one opening marker, four closing markers and 507 latent-end markers. The SFT checkpoint produced a letter on all 150 questions at each budget. Across sampled training responses, the format reward rate fell from 96.28% on updates 1–100 to 50.91% on updates 1,401–1,500. Exact conditional KL on replayed prefixes rose from 0.0793 to 0.8965 over the same windows.

This experiment used the local SFT checkpoint, a 64-token training completion cap and a constant learning rate. Its two answer types cover 30,458 of the 38,870 annotated ViRL rows. The 1,500 updates used 6,000 distinct rows sampled from those two pools. The released launcher sets a 512-token completion cap, cosine scheduling with 3% warmup and 0.1 weight decay. Its trainer masks tokens from the opening marker through the latent span up to the closing marker. The local calibration scores the opening marker and masks the actions sampled during latent feedback. These differences define the checks needed before testing the released recipe. [LVR Table 2](https://arxiv.org/html/2509.24251v2#S4.T2) · [Released launcher](https://github.com/VincentLeebang/lvr/blob/637a9f7e17e865b1372b65f182197fbc4a5a1449/scripts/finetune_lvr_stage2_3b.sh) · [Released trainer](https://github.com/VincentLeebang/lvr/blob/637a9f7e17e865b1372b65f182197fbc4a5a1449/src/trainer/grpo_trainer.py#L740-L757)

### Run the released settings on the full ViRL pool

Run the 1,500-update recipe from the original local 3B SFT checkpoint.

```sh
uv run --frozen --extra train --extra eval -m methods.lvr.grpo_calibration \
  --recipe released --checkpoint runs/lvr-3b-sft/model \
  --annotations data/lvr/lvr_data/virl39k.json --images data/lvr/images \
  --output runs/lvr-3b-grpo-released
```

The recipe shuffles all 38,870 ViRL questions with seed 42 and uses four distinct questions per update. It generates eight responses per question with temperature 0.9, top-k 50, eight latent steps and a 512-token completion cap. Training caps the prompt at 4,096 tokens and the image at 2,560 visual tokens. Accuracy uses symbolic verification and falls back to answer-string equality. The token loss follows the released LVR-span mask and normalizes by the scored tokens in each four-response microbatch. AdamW uses peak learning rate 5e-6 and weight decay 0.1 on matrix weights. A cosine schedule warms up for 45 updates. [Released launcher](https://github.com/VincentLeebang/lvr/blob/637a9f7e17e865b1372b65f182197fbc4a5a1449/scripts/finetune_lvr_stage2_3b.sh) · [Released reward functions](https://github.com/VincentLeebang/lvr/blob/637a9f7e17e865b1372b65f182197fbc4a5a1449/src/train/reward_funcs.py)

The single-GPU implementation processes the groups sequentially. By default it uses the policy rollout's latent vectors for both policy and frozen-reference KL scoring. The released reference recreates latents with its own weights. The training horizon and checkpoint derive from the paper's 1,500-update target and the independent local SFT run.

Pass the original ViRL `images.zip` directly to `--images` to read archive members without extraction. The input manifest checks the same uncompressed image bytes in both layouts.

The trainer saves every 100 updates by default. Use `--save-at 5` to save an additional early checkpoint. To resume, keep the same step target, SFT checkpoint and dataset and pass `--resume PATH` and a fresh `--output` directory. Model, AdamW, scheduler and RNG states restore the next update using the original learning-rate schedule and batch order. Run the evaluation command for each of the fixed budgets 4, 8 and 16 once the checkpoint is ready.

```sh
uv run --frozen --extra train --extra eval scripts/baseline.py lvr --size 3b \
  --checkpoint runs/lvr-3b-grpo-released/checkpoint-1500 --lvr-steps 8 \
  --batch-size 16 --output results/lvr-3b-grpo-released-8
```

### Full-pool 3B GRPO results

Starting from the independent 3B SFT checkpoint, the released-settings recipe completed 1,500 optimizer updates on 6,000 distinct questions sampled from the 38,870-question ViRL pool. Each update used four questions and eight responses per question. The results below use the final checkpoint, greedy decoding and the same prompt, target and document hash for each paired SFT and RL prediction. Scores are percentages. V* subsets also appear in V* overall.

| Metric | Denominator | SFT 4 | RL 4 | SFT 8 | RL 8 | SFT 16 | RL 16 | Fixed / lost at 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V* overall | 191 | 68.59 | 73.30 | 69.11 | 74.35 | 69.63 | 73.82 | 21 / 11 |
| V* Direct Attributes | 115 | 74.78 | 79.13 | 74.78 | 80.00 | 76.52 | 79.13 | 7 / 1 |
| V* Relative Position | 76 | 60.53 | 65.79 | 59.21 | 65.79 | 59.21 | 65.79 | 15 / 10 |
| MMVP questions | 300 | 64.67 | 63.00 | 65.33 | 63.33 | 65.00 | 63.67 | 44 / 50 |
| MMVP pairs | 150 | 33.33 | 30.67 | 34.67 | 32.00 | 36.00 | 32.00 | 17 / 21 |
| BLINK IQ-Test | 150 | 30.00 | 32.00 | 31.33 | 32.00 | 29.33 | 32.00 | 15 / 14 |
| BLINK Jigsaw | 150 | 52.67 | 47.33 | 52.67 | 47.33 | 52.67 | 47.33 | 71 / 79 |

At each budget, SFT answered A on all 150 Jigsaw questions and RL answered B on all 150. Their scores equal the frequencies of those labels. Both models produced an answer on every IQ-Test question. V* subsets run as separate evaluator tasks, so their predictions can differ from the corresponding rows in the overall task.

At eight steps, the paper reports RL scores of 67.0 on V*, 55.3 on MMVP, 32.0 on IQ-Test and 52.7 on Jigsaw. The local V* gain over SFT was 5.24 percentage points and MMVP question accuracy fell by 2.00 points. The local and published base scores also differ. The training format reward rose from 92.28% over updates 1–100 to 99.69% over 1,401–1,500. The accuracy reward on these different training questions went from 35.34% to 29.91%. [Paper, Table 2](https://arxiv.org/html/2509.24251v2#S4.T2)

#### Independent reference replay

Repeat the released-settings command with `--independent-reference` and a fresh output directory. This variant reconstructs the latent replay inputs with the frozen reference weights. The run reused the same starting SFT checkpoint, 6,000 question IDs, image bytes, optimizer settings and update count. The 1,500 updates took about 9 h 35 min on one A100 80 GB, with a peak of 72.2 GiB allocated. Mean update time was 22.6 s.

Each budget used 16 concurrent requests and produced 982 predictions, including the V* subset tasks. We matched document IDs, document hashes, prompts and target labels with the shared-latent GRPO run. Scores are percentages.

| Metric | Denominator | Shared 4 | Independent 4 | Shared 8 | Independent 8 | Shared 16 | Independent 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V* overall | 191 | 73.30 | 75.92 | 74.35 | 75.92 | 73.82 | 75.39 |
| V* Direct Attributes | 115 | 79.13 | 80.87 | 80.00 | 80.87 | 79.13 | 80.87 |
| V* Relative Position | 76 | 65.79 | 68.42 | 65.79 | 68.42 | 65.79 | 67.11 |
| MMVP questions | 300 | 63.00 | 63.00 | 63.33 | 63.00 | 63.67 | 63.33 |
| MMVP pairs | 150 | 30.67 | 26.67 | 32.00 | 26.67 | 32.00 | 26.67 |
| BLINK IQ-Test | 150 | 32.00 | 30.00 | 32.00 | 30.00 | 32.00 | 31.33 |
| BLINK Jigsaw | 150 | 47.33 | 48.00 | 47.33 | 47.33 | 47.33 | 48.00 |

At eight steps, the independent reference corrected 16 V* answers and lost 13 relative to shared replay. MMVP pair accuracy fell by eight correctly answered pairs. Jigsaw predictions shifted from all B to 140 A and 10 B, with 71 correct answers in both runs.

#### Full-pool GRPO inference throughput

On one A100 80 GB, the final 3B checkpoint decoded the same first 64 V* questions at eight latent steps. Of the 64 images, 53 had a longest edge above 2,048 pixels. The warmed SGLang engine used BF16, a memory fraction of 0.55, a 512-token completion cap and image limits of 128–5,120 visual tokens. Timings include image preprocessing. Driver measurements were sampled during generation.

| Concurrent requests | Questions/s | Mean GPU utilization (%) | Peak GPU memory (GiB) |
| ---: | ---: | ---: | ---: |
| 16 | 1.836 | 89.4 | 48.82 |
| 32 | 1.862 | 94.8 | 48.87 |
| 64 | 1.891 | 93.9 | 48.92 |

The single-command runner defaults to 64 concurrent requests. The stored full-pool RL accuracy table used concurrency 16.

#### MMVP scoring control

At eight latent steps we compared the released 7B model on the original 300 MMVP questions under two evaluation protocols. With the original option formatting, Transformers SDPA and the original CSV labels, the released weights answered 215/300 correctly (71.67%), matching the paper's headline score. The SHA-256 of the original CSV was `f10b751410b678f8c922124c2b6dd0d6370d78d3dffc9e83458d109b0746e12f`. The pinned lmms-eval/SGLang predictions differed on 19 answer letters. Those predictions scored 216/300 on the original labels and 220/300 on the corrected labels. Thus four points in the count came from the four label changes and one net point from different predictions. The protocols also differ in prompts and runtime, so this comparison does not isolate the effect of either one. [Released inference and prompt](https://github.com/VincentLeebang/lvr/blob/637a9f7e17e865b1372b65f182197fbc4a5a1449/evaluation/evaluation.py) · [LVR Table 1](https://arxiv.org/html/2509.24251v2#S4.T1)

Rescoring the existing 3B predictions with the original labels changed SFT from 196 to 194 correct and left GRPO at 190. The MMVP decline after RL persists under either label set.

We also reran all three 7B checkpoints on the pinned MMVP image dataset with the released evaluator's question and option formatting, original CSV labels, and answer extraction. The evaluator used lmms-eval and SGLang on one A100, BF16, greedy decoding, a 512-token completion cap, 16 concurrent requests and 128–5,120 visual tokens. LVR checkpoints used a fixed eight-step budget. Document IDs, hashes, prompts and targets matched across runs.

| 7B checkpoint | Questions | Pairs | Fixed / lost versus base |
| --- | ---: | ---: | ---: |
| Qwen2.5-VL-Instruct | 217/300 (72.33%) | 70/150 (46.67%) | — |
| Local LVR-SFT | 217/300 (72.33%) | 70/150 (46.67%) | 14 / 14 |
| Released LVR | 216/300 (72.00%) | 70/150 (46.67%) | 14 / 15 |

The published comparison reports a five-point gain on MMVP. The matched local comparison found equal accuracy for the base and the independently trained LVR checkpoint. [Paper Table 1](https://arxiv.org/html/2509.24251v2#S4.T1)

## LUT

1. Freeze a seeded 60,000-example Visual-CoT sample with stable IDs and source subsets. Project it to image, question and answer. Record the source revision and sample digest so the vanilla SFT control and LUT teacher see the same examples. Treat the sample as a reproduction choice until the authors' exact IDs can be verified.
2. Start with an eight-latent Qwen2.5-VL-7B teacher. On a small batch, verify that question and answer tokens cannot attend to image tokens, latent tokens can read the image, and only answer positions contribute to token cross-entropy. Overfit the batch and inspect latent decorrelation before scaling.
3. Score the teacher trajectory and a per-step norm-matched random trajectory with the frozen base student. Replay identical answer tokens under teacher forcing. Build the curriculum below. Track retention per subset and compare total retention with the published 93.5%.
4. Distill into a fresh base student with all-layer cosine alignment and answer cross-entropy. Compare with vanilla SFT and shuffled-order distillation. Then add LAPO on the 15K ZwZ-RL-VQA and 9K ViRL mixture. Verify the attribution gates and the sign of latent advantages on a small rollout.
5. Report all four inference budgets (8, 10, 12, 16) and the paper's best-per-benchmark aggregate. The four-suite mean in Table 1 is 68.45 for LUT-SFT and 69.96 after LAPO. Keep MMStar, BLINK and VisualPuzzles as secondary evaluations. [LUT, §§3–4](https://arxiv.org/html/2608.00743v1#S3)

### Prepare the Visual-CoT sample

Point `--images` at the extracted `cot_image_data` directory from the pinned Visual-CoT release. An existing copy with the same subset directories also works. On a fresh machine, download the release's `cot_images_tar_split/cot_images_*` parts and extract their concatenated tar archive in filename order. [Pinned data and image archive](https://huggingface.co/datasets/deepcs233/Visual-CoT/tree/223d2d8c1146fda2bb918801b8276c587b78b61c)

```sh
uv run --frozen -m methods.lut.prepare --images data/cot_image_data --output data/lut/train.jsonl
```

The command downloads and verifies `viscot_363k.json`. Pass `--annotations PATH` to use a local copy. The file contains 404,120 training dialogues. Each output row points to the original image and carries the question and final answer, the subset, the source question ID and a unique ID derived from the source row index. The conversion strips the grounding request and skips the intermediate box and cropped view.

Our default draw samples 60,000 rows without replacement with seed 42. It covers ten subsets and 50,082 distinct image paths. The output SHA-256 is `cfb3eff3d84f80b1dbb089eeaec6e087e983338cbea71e3cf17f02b4bb0e90a9`. The command checks each path and prints the counts and checksum. Use this same JSONL for the LUT teacher and the vanilla SFT control. The LUT paper describes a random draw and does not specify its IDs. [LUT training data](https://arxiv.org/html/2608.00743v1#S4.SS1)

### Build the LUT curriculum

The implemented CPU stage takes frozen-judge scores. Each JSONL row carries a globally unique sample ID, a source subset and two lists of natural log probabilities for the same ordered answer tokens. The scorer must exclude prompt tokens, padding and latent positions from both lists.

```json
{"id":"ocr-17","subset":"ocr","teacher_logprobs":[-0.4,-0.2],"control_logprobs":[-1.2,-0.6]}
```

```sh
uv run --frozen -m methods.lut.curriculum scores.jsonl --seed 42 > curriculum.json
```

The manifest contains input and filtered counts and two ordered ID lists. Consume `low` followed by `high`. Each retained example has mean teacher minus mean control log probability strictly above −0.5. Within each subset, the lower half by rank goes to the first stage. We break ties by sample ID and put the middle example of odd-sized subsets in the second stage. The seed controls shuffling within each stage. Save the score file with the teacher, judge and random-control revisions to reproduce the ordering. [LUT trajectory selection and distillation](https://arxiv.org/html/2608.00743v1#S3.SS2)

## HyLaR

1. Pin the author implementation and verify which processed Zebra-CoT trajectories and weights are available. Audit category counts against the 96,193 SFT examples in Table S2. Inspect a multi-canvas example from source images through token positions and loss masks. Record any differences in filtering or canvas length.
2. Reproduce cold-start SFT with the frozen SigLIP2 encoder and trainable canvas compressor. Verify the reference forward pass on a fixed example and check text/canvas transitions under greedy inference. Compare the 7B checkpoint with the published SFT row before adding RL.
3. Implement DePO on the deduplicated DeepEyes, Thyme and CodeDance mixture. Compare discrete and continuous clipping, the vMF term and the released magnitude convention against the reference on a fixed rollout. Record judge version and rewards. Compare SFT and DePO on the pinned HyLaR suite, then repeat at 3B for the scale comparison. [HyLaR, §§3–4 and appendix](https://arxiv.org/html/2604.20328v2) · [Author implementation](https://github.com/EthenCheng/HyLaR)

## Completing each reproduction

Land each method's pilot, full training recipe and results in reviewable increments. Give each finished method one command from pinned inputs through evaluation. Save checkpoint and data revisions, seed, effective batch, decode settings, per-question predictions and metric denominators. With SGLang and the pinned lmms-eval harness, compare concurrency 16, 32 and 64 on the same high-resolution inputs and record questions per second, GPU utilization and peak memory. Use the fastest stable setting per suite.

## LUT teacher pilot

Run one process per GPU with torchrun. The pilot repeatedly presents the first `WORLD_SIZE` rows of the seeded sample, one per rank, and saves the final teacher and processor. A single-node example follows.

```sh
uv run --frozen --extra train torchrun --standalone --nproc-per-node=8 --module methods.lut.teacher --data data/lut/train.jsonl --images data/cot_image_data --output runs/lut-teacher-pilot
```

Each rank decodes eight continuous steps using the previous final-layer state as the next input. The causal mask restricts access to image keys to image queries and the latent span. The closing boundary predicts the first answer token. Loss combines mean answer cross-entropy and the mean squared off-diagonal cosine similarity of the latent states. Pilot choices include a frozen vision encoder, a 512-token image cap, decorrelation weight 0.1, BF16 weights and 24 AdamW updates at 1e-5. The log averages both terms across ranks. [LUT teacher objective](https://arxiv.org/html/2608.00743v1#S3.SS2)

On 16 A100 80 GB GPUs, the pilot completed 24 updates on the first 16 records of the default 60K sample. Mean answer cross-entropy across ranks was 15.77 on the first update and 10.27 on the last. Averaging the first and last four updates gives 14.39 and 10.51. The decorrelation term moved from 0.333 to 0.281. These measurements describe the training batch. Held-out accuracy and trajectory utility remain to be measured.

### Train and validate the teacher on the full sample

Pass `--full-epoch` to train once through the seeded JSONL in file order. At 16 ranks this gives 3,750 updates on 60,000 examples. Each rank consumes a different example at each update. Use the same torchrun rendezvous settings for training and validation.

```sh
uv run --frozen --extra train torchrun --standalone --nproc-per-node=8 --module methods.lut.teacher --full-epoch --data data/lut/train.jsonl --images data/cot_image_data --output runs/lut-teacher
uv run --frozen --extra train torchrun --standalone --nproc-per-node=8 --module methods.lut.validate_teacher --teacher runs/lut-teacher --train data/lut/train.jsonl --annotations data/viscot_363k.json --images data/cot_image_data
```

Intermediate checkpoints at multiples of 1,000 updates contain the processor, weights and each rank's optimizer state. Resume into a fresh output directory with `--full-epoch --resume-from PATH`, the original data and the same number of ranks.

Validation measures the teacher-specific quantities used for distillation. It selects 512 distinct Visual-CoT images absent from the training sample. The teacher predicts the reference answer through its trained visual bottleneck. A frozen base judge scores those answer tokens with either the teacher trajectory or random vectors matched to its per-step norms. The output `held-out.json` records answer cross-entropy, token accuracy, exact reference-prefix rate, utility differences and retention at the paper's threshold. Prefix matching ends at the last reference token. The report includes per-question values for paired analysis.

The paired trajectory audit compares the two latent index conventions and tests the learned delimiter inputs on disjoint held-out images. [Audit and reproduction commands](lut-trajectory-audit.md)

### Distill the full LUT student

Run the following command inside a 16-process distributed launch. On one node, use `torchrun --standalone --nproc-per-node=N` with one process per GPU. For multiple nodes, supply the usual torchrun rendezvous arguments.

```sh
uv run --frozen --extra train python -m methods.lut.student --teacher runs/lut-teacher --data data/lut/train.jsonl --images data/cot_image_data --output runs/lut-student
```

The command scores all training examples using eight teacher recurrent inputs, matched random vectors and the learned teacher delimiter embeddings in the frozen judge. It caches retained targets in bfloat16 as eight slot outputs from every decoder layer. It applies the strict −0.5 threshold and trains a fresh base student for one epoch in the low-to-high curriculum using ordinary causal attention, answer cross-entropy and cosine alignment. The visual encoder is frozen. The learning rate is 1e-5 and the alignment coefficient is 1.0 in this reproduction.

Repeat the same command with the same output directory and world size after interruption. Each completed block of 16 source examples has an atomic score manifest. Student training resumes at the next update after the latest published checkpoint, including optimizer partitions, RNG states and position in the ordered curriculum. The default checkpoint interval is 250 updates. The final numbered checkpoint contains the student weights and its processor.

### Continue LUT with end-of-answer supervision

This ablation appends the Qwen chat terminator `<|im_end|>` to the student answer targets. It adds one supervised position after the final answer token. The previous run provides the starting weights, curriculum and cached teacher states. The new epoch starts with a fresh AdamW optimizer at a learning rate of 5e-6. Four ranks with four accumulation steps preserve the 16-example update batch. The final update uses all remaining examples.

```sh
uv run --frozen --extra train torchrun --standalone --nproc-per-node=4 \
  -m methods.lut.student --continue-from runs/lut-student/checkpoint-3367 \
  --data data/lut/train.jsonl --images data/cot_image_data \
  --accumulation-steps 4 --save-every 500 --output runs/lut-student-eos
```

Restart with the same command to resume the continuation. Compare the final checkpoint with the starting checkpoint at eight latent steps using the same evaluation protocol below. Track the fraction of completions that reach the generation cap alongside overall scores.

### Evaluate LUT generation

Pass the final numbered student checkpoint to the SGLang runner and choose the latent budget. The four multiple-choice perception benchmarks use the student's training limits of 128 to 512 visual tokens per image. Run the control with the same flag to match image preprocessing, prompts and the 32-token answer budget.

```sh
uv run --frozen --extra eval scripts/baseline.py lut --lut-core --lut-steps 8 \
  --checkpoint runs/lut-student/checkpoint-3367 --batch-size 16 --output results/lut-sft-8
uv run --frozen --extra eval scripts/baseline.py lut --lut-core \
  --batch-size 16 --output results/lut-base
```

The decoder emits the opening delimiter, feeds each continuous state back as the next input embedding, then emits the closing delimiter and decodes the answer. The answer scorer receives text with special tokens removed. The count of generated tokens includes the latent placeholders and delimiters. Report the eight-step result separately from the best score per benchmark across budgets 8, 10, 12 and 16. [LUT inference and evaluation](https://arxiv.org/html/2608.00743v1#S4.SS1)
