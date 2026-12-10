# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: openrouter
- Team lead: @PatrickTobler
- Branch of the public fork that holds the final code: work

## What changed and why

`replies/` adds a post-training task to Halo: write a reply to a post on X that does not read as AI. cmo.xyz, a
marketing agent, needs this because replies written by current models are spotted at once. In cmo.xyz the agent
will pick posts in a founder's field, this model will draft the replies, and the founder approves each one before
it is posted. Qwen3-4B is first
trained with Halo SFT on 4,834 real post and reply pairs, then with four rounds of Halo offline GRPO. In each
round the current model writes six replies per post, judge models try to tell each one from the real reply, and
that verdict is the reward; short replies and overused openings earn less so that training does not collapse into
stock quips. The eval is the same blind test on 248 held-out posts, with one judge that never took part in
training. `strategy/` holds an earlier task from the same project and is not part of this result.

## Result

The metric is the share of posts where a judge model names the real human reply as the AI one, as a fraction,
mean of 3 judges. Base model: 0.0273. This model: 0.4168. Real replies score 0.5 by construction.

Conditions: 248 held-out posts, sampling seeds 0, 1 and 2 (3 repeats), temperature 0.8, judges
google/gemini-3.8-flash, openai/gpt-5-mini and anthropic/claude-sonnet-5.5. Served with vLLM 0.32.0 on one L4;
trained on one RTX 6000 PRO.

- seed 0: 0.0296 to 0.4245
- seed 1: 0.0282 to 0.4122
- seed 2: 0.0242 to 0.4137
- judge google/gemini-3.8-flash, never used in training: 0.0 to 0.3486
- judge openai/gpt-5-mini: 0.082 to 0.5175
- judge anthropic/claude-sonnet-5.5: 0.0 to 0.3844
- replies judged on-topic: 0.9941 to 0.9755
- GSM8K accuracy, 200 questions, general check: 0.91 to 0.85 (a regression)

## How to reproduce

```bash
python replies/evaluate.py
```

The command scores the model served by the vLLM server at `VLLM_SERVER_URL` and needs `OPENROUTER_API_KEY` for the
judges. `bash replies/serve_and_eval.sh Padierfind/qwen3-4b-x-replies out/` starts the server and runs it. One GPU,
about 45 minutes. Training: `halo launch grpo/offline replies/configs/grpo-v6.yaml` is the last of five runs
(`sft-v1`, then `grpo-v3` to `grpo-v6`), measured on one RTX 6000 PRO.

## What it builds on

- https://huggingface.co/datasets/jacksoncsie/Famous-Keyword-Twitter-Replies (MIT): the source of the post and
  reply pairs.

## Limits

Two of the three eval judges also scored the training reward. The model invents personal claims, as people on X
do, so its output needs review before a brand account posts it. General ability dropped on GSM8K. English only,
one source dataset, no test with human raters.

## Acknowledgment

- Rules read and accepted by: @PatrickTobler, 2026-12-03
