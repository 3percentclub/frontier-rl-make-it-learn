# Make it learn: RL for language models, done small

A plain-English lecture on reinforcement learning (RL) for language models, from the **Frontier track** of the 3 Percent Club Winter 2027 AI fellowship.

The audience is builders who write Python but don't have a statistics or ML background. The goal: by the end of one night, every fellow has trained a small open model with RL against a reward they wrote, and can explain why it did (or didn't) get better.

## What's here

| Path | What it is |
| --- | --- |
| [`slides/index.html`](slides/index.html) | 12-slide lecture deck. Open it in a browser and use the arrow keys. Print to PDF for a handout. |
| [`examples/rewards.py`](examples/rewards.py) | The demo's reward functions (`format_reward`, `correctness_reward`) in TRL's reward-function format, plus a tiny `group_advantages` to show GRPO's core idea. |
| [`examples/make_it_learn.ipynb`](examples/make_it_learn.ipynb) | The class notebook: score Qwen3-0.6B on held-out GSM8K questions (Date 1), train it with GRPO + LoRA, plot the reward curve, and score the same questions again (Date 50). [Open in Colab](https://colab.research.google.com/github/3percentclub/frontier-rl-make-it-learn/blob/main/examples/make_it_learn.ipynb), pick a T4 GPU, then Run all. |

Run the reward example (no GPU or installs needed):

```bash
python examples/rewards.py
```

## The lecture in one page

1. **Three ways a model learns:** pretraining (read the library), fine-tuning (copy the chef), RL (cook for a judge).
2. **The RL loop:** task, several tries, a checker scores each try, nudge toward the better ones, repeat.
3. **Environments:** tasks + harness + checker + state. This is how labs train agents now.
4. **GRPO in plain English:** score a group of tries, then compare each to the group average.
   `advantage = (score - group average) / group spread`
5. **Rewards:** checkable rewards beat fuzzy judges. Mix them (format + correctness).
6. **Warning:** if the checker has a loophole, the model will find it (reward hacking, covered the following week).

## How the night runs (2.5 hours)

- **Lecture, 25 min:** the slides
- **Live demo, 15 min:** GRPO on a small model (Qwen3-0.6B with LoRA, sized for a free Colab T4) for grade-school math with TRL's `GRPOTrainer`
- **Build, 75 min:** Level A runs the demo, Level B trains against their own environment's checker, Level C compares small + RL against a bigger untrained model
- **Show and tell, 20 min:** reward curve, one before/after, one weird thing
- **Homework:** test on hidden tasks. Did it really learn, or did it learn to please the checker?

## Where it sits in the track

1. How a 2026 AI model gets made
2. Graders you can't fool (evals)
3. Build an environment for your agent
4. **Make it learn (this lecture)**
5. Teacher and student: on-policy distillation and reward hacking

## Training sketch

```python
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from examples.rewards import format_reward, correctness_reward

trainer = GRPOTrainer(
    model="Qwen/Qwen3-0.6B",
    reward_funcs=[format_reward, correctness_reward],
    train_dataset=dataset,  # needs "prompt" and "answer" columns
    peft_config=LoraConfig(r=16, task_type="CAUSAL_LM"),
    args=GRPOConfig(
        output_dir="make-it-learn",
        num_generations=4,          # tries per task
        max_completion_length=256,
        bf16=False,                 # TRL defaults bf16 on; the free T4 has no bf16
        fp16=True,
    ),
)
trainer.train()
```

The full, runnable version is the notebook above. It passes a CPU smoke test (`SMOKE_TEST=1`: 2 training steps, 4 questions); the full T4 run and its real reward curve still need to be recorded before class. Tonight's tasks are one-turn so they train fast; multi-step agents use the same reward math with tool calls inside each try.

## Further reading

- Hugging Face TRL, [GRPO Trainer docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- Shao et al., *DeepSeekMath* (introduced GRPO)
- [NVIDIA NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) and [NeMo RL](https://github.com/NVIDIA-NeMo/RL)
- [Prime Intellect verifiers](https://github.com/PrimeIntellect-ai/verifiers)
- GLM-4.5 technical report (arXiv 2508.06471), section 3.3 on agentic RL
- Thinking Machines, *On-Policy Distillation* (Oct 2025)

## Author

Maria Ashby, founder of [3 Percent Club](https://3percentclub.org).

Code is MIT licensed. Slides and text are CC BY 4.0.
