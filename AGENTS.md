# AGENTS.md

## Project goal
Implement a bachelor's thesis project for rice growth stage image classification.

## Task summary
- 7-class rice growth stage classification
- Backbone: ResNetRS50
- Baseline loss: CrossEntropyLoss
- Future method: Gaussian noise perturbation + feature consistency constraint
- Total loss:
  L_total = L_ce + lambda * L_cons
  where L_cons = ||f(x) - f(x')||^2

## Classes
0_Seedling
1_Tillering
2_Jointing
3_Booting
4_Heading
5_Filling
6_Maturity

## Dataset structure
Datasets are already organized by resolution and split:
224/train/<class_name>
224/val/<class_name>
224/test/<class_name>

and similarly for:
256/
384/
512/

Use ImageFolder-style loading unless there is a strong reason not to.

## Core experimental rules
- Do not re-split the dataset in code.
- Use train for training, val for model selection, and test only for final evaluation.
- Primary selection metric: Macro-F1
- Secondary metric: Accuracy
- Also report per-class metrics and confusion matrix.
- Save the best checkpoint based on validation Macro-F1, not train loss.
- Keep experiments modular and configuration-driven.

## Planned experiment order
1. Minimal baseline
2. Resolution comparison
3. Sigma comparison
4. Lambda comparison
5. Ablation experiments
6. Final test evaluation
7. Visualization and error analysis

## Engineering rules
- Use PyTorch.
- Keep code modular and readable.
- Prefer simple, correct, runnable code over premature optimization.
- Keep baseline / noise_only / consistency modes clearly separable.
- Every stage should have a runnable entry point.
- Always provide example run commands.
- Save logs, config, checkpoint, and metrics outputs in a clear experiment directory.

## Expected outputs per experiment
- train loss
- val loss
- val accuracy
- val macro-f1
- classification report
- confusion matrix
- best checkpoint
- experiment config record