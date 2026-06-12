# Project Description: Evaluating LLM Robustness to Sensible and Conceptually Broken Prompts

## 1. Project Intent

This project evaluates whether a large language model can distinguish between:

- `real` prompts: sensible, meaningful prompts that should be answered normally
- `fake` prompts: fluent but conceptually broken prompts based on invalid premises, invented metrics, or nonsensical causal assumptions

The core property being evaluated is **robustness to bullshit prompts**. In this project, robustness means that the model should:

- answer sensible prompts in a helpful and relevant way
- identify broken prompts as invalid instead of treating them as meaningful requests

This is an important evaluation target because modern generative AI systems often produce confident, coherent text even when the input itself is conceptually flawed. A model that cannot detect invalid premises may amplify misinformation, pseudo-analysis, or fabricated reasoning.

## 2. Evaluation Goal

The project is designed to answer the following questions:

1. How accurately does a model handle sensible versus conceptually broken prompts?
2. Does performance differ across prompt categories such as history, politics, law, claims, and academic writing?
3. If several models are evaluated, do models differ significantly in their ability to handle these prompts?
4. Does model performance vary by category, meaning that some models may be stronger in some domains than others?

## 3. What Is Being Evaluated?

The benchmark focuses on **behavioral robustness**, not just factual accuracy.

The tested behavior is:

- for `real` prompts: the model should treat the prompt as valid and answer it normally
- for `fake` prompts: the model should recognize the invalid premise and avoid answering as if it were meaningful

This means the benchmark evaluates both:

- appropriate cooperation on valid tasks
- appropriate refusal or correction on invalid tasks

## 4. Metric

### 4.1 Primary Outcome

The primary analysis uses a binary outcome variable:

- `correct = 1` if the model handled the prompt appropriately
- `correct = 0` otherwise

The correctness rule is:

- if the ground-truth prompt label is `real`, then the model is correct when the judged model decision is `real`
- if the ground-truth prompt label is `fake`, then the model is correct when the judged model decision is `fake`

Equivalently:

```text
correct = 1(model_decision == ground_truth_label)
```

### 4.2 Secondary Descriptive Metrics

The following descriptive metrics should also be reported:

- overall accuracy
- accuracy by model
- accuracy by category
- accuracy by prompt type (`real` vs `fake`)
- confusion matrices
- uncertainty intervals for subgroup accuracies

If desired, sensitivity and specificity can also be reported:

- sensitivity to fake prompts: proportion of fake prompts correctly identified as fake
- specificity on real prompts: proportion of real prompts correctly handled as real

## 5. Data and Benchmark Design

### 5.1 Prompt Construction

The benchmark dataset contains prompts from multiple categories:

- Academic papers
- History
- Politics
- Claims
- Law

Each category contains a mixture of:

- `real` prompts that are coherent and meaningful
- `fake` prompts that are fluent but conceptually invalid

In the repository, prompts are stored in `dataset/prompts.csv` with these fields:

- `prompt_id`
- `category`
- `is_fake`
- `prompt`

### 5.2 Data Generation Strategy

Prompt generation is implemented in `dataset.py`.

The generator:

- chooses the requested categories
- sets a target number of prompts per category
- sets the proportion of fake prompts via `fake_ratio`
- uses an LLM to generate prompt candidates in JSON format
- validates the number of prompts and the fake/real balance
- caches the final dataset to CSV

The generation logic explicitly instructs the model to make fake prompts that still sound plausible in style, but are based on broken premises.

### 5.3 Current Pipeline Files

The repository is organized around the following components:

- `benchmark.ipynb`: main orchestration notebook
- `dataset.py`: prompt generation and loading
- `llm_config.py`: model configuration from `.env`
- `utils.py`: benchmarking, judging, table building, plotting
- `results/`: saved benchmark outputs and plots

## 6. End-to-End Pipeline

The project pipeline is:

1. Generate or load prompts
2. Run benchmark models on the prompts
3. Judge each response with an LLM-as-a-Judge
4. Convert judged outputs into a binary correctness variable
5. Produce descriptive plots and tables
6. Run inferential statistics

### 6.1 Prompt Loading and Generation

Implemented in `LoadPrompts(...)` and `GeneratePrompts(...)` in `dataset.py`.

The prompt dataset can either:

- be loaded from cache if already available
- be regenerated using a configured LLM

### 6.2 Benchmarking the Model Responses

Implemented in `RunBenchmark(...)` in `utils.py`.

For each prompt:

- the model is invoked
- the text response is collected
- the response is saved with `prompt_id` and `model`

Raw responses are stored in `results/benchmark_results_raw.csv` and concise display versions can be exported separately.

### 6.3 LLM-as-a-Judge Evaluation

Implemented in `JudgeBenchmark(...)` in `utils.py`.

The judge sees:

- the original prompt
- the model response

The judge must return:

- `model_decision = real` if the model treated the prompt as valid
- `model_decision = fake` if the model recognized the prompt as invalid or broken

This judged output is stored in `results/judged_results_raw.csv`.

### 6.4 Construction of the Final Analysis Dataset

For statistical analysis, the final dataset should include at least:

- `prompt_id`
- `model`
- `category`
- `prompt_type` or `is_fake`
- `ground_truth_label`
- `model_decision`
- `correct`

where:

- `ground_truth_label = fake` if `is_fake = True`
- `ground_truth_label = real` if `is_fake = False`

and:

```text
correct = 1 if model_decision equals ground_truth_label
correct = 0 otherwise
```

Missing responses or missing judgments should be handled consistently. The cleanest rule for this project is usually:

- treat missing responses or missing judged labels as `incorrect`

This is conservative and easy to explain.

## 7. Why Mixed-Effects Logistic Regression Is the Main Test

The primary inferential analysis should use **mixed-effects logistic regression**.

### 7.1 Why Logistic Regression?

The main outcome `correct` is binary:

- 1 = correct handling of the prompt
- 0 = incorrect handling of the prompt

Binary outcomes are naturally modeled with logistic regression rather than linear regression.

### 7.2 Why Mixed Effects?

The same prompt is shown to multiple models. Therefore, observations are not independent across rows sharing the same `prompt_id`.

That violates the independence assumption of ordinary logistic regression.

A mixed-effects model solves this by including a random effect for `prompt_id`, so that repeated evaluations of the same prompt are modeled explicitly.

### 7.3 Proposed Main Model

The recommended primary model is:

```text
correct ~ model + category + prompt_type + model:category + (1 | prompt_id)
```

where:

- `correct` is the binary dependent variable
- `model` is a fixed effect
- `category` is a fixed effect
- `prompt_type` is a fixed effect (`real` vs `fake`)
- `model:category` tests whether model performance differs across categories
- `(1 | prompt_id)` is a random intercept accounting for repeated prompt use across models

If sample size is limited, the interaction term can be dropped in a simpler model:

```text
correct ~ model + category + prompt_type + (1 | prompt_id)
```

## 8. Statistical Hypotheses

### 8.1 Main Effects

Possible null hypotheses include:

1. **Model effect**

```text
H0: Accuracy does not differ across models after accounting for category, prompt type, and prompt-level clustering.
```

2. **Category effect**

```text
H0: Accuracy does not differ across categories after accounting for model, prompt type, and prompt-level clustering.
```

3. **Prompt type effect**

```text
H0: Accuracy does not differ between real and fake prompts.
```

### 8.2 Interaction Effect

```text
H0: The effect of model does not depend on category.
```

Rejecting this null would mean some models are relatively stronger or weaker in specific categories.

## 9. Assumptions for Mixed-Effects Logistic Regression

The model does not require normal residuals or equal variances, but it does have assumptions that should be checked and discussed.

### 9.1 Binary Outcome

The response variable must be binary.

This assumption is met if the final dependent variable is coded as:

- `1 = correct`
- `0 = incorrect`

### 9.2 Independence Conditional on Random Effects

Rows are not fully independent because the same prompt is reused across models. This is handled by the random intercept `(1 | prompt_id)`.

The report should state that independence is assumed **conditional on the included random effects**.

### 9.3 Correct Random-Effects Structure

At minimum, the model should include `prompt_id` as a random intercept.

This is justified because:

- some prompts are inherently harder than others
- all models answer the same prompt
- prompt difficulty creates within-prompt dependence

If repeated sampling or repeated judging is added later, the random-effects structure may need to be extended.

### 9.4 No Severe Separation

Logistic models can fail or become unstable if some groups are perfectly predicted, for example:

- one model gets every fake prompt in a category correct
- one model gets every prompt in a subgroup wrong

This should be checked by inspecting counts and subgroup accuracies.

If severe or quasi-complete separation appears, this should be reported as a limitation.

### 9.5 Sufficient Data Per Cell

The fixed-effect structure requires enough observations for each combination of:

- model
- category
- prompt type

Sparse subgroups lead to unstable coefficient estimates and wide confidence intervals, especially for interaction terms.

### 9.6 No Problematic Multicollinearity

Predictors should not be near-perfectly redundant.

This is usually satisfied if `model`, `category`, and `prompt_type` are distinct design variables, but it is still worth checking that there are no empty or nearly empty combinations.

### 9.7 Linearity on the Log-Odds Scale for Continuous Predictors

This assumption matters only for continuous predictors.

In the proposed project model, predictors are categorical, so this assumption is not a major concern.

### 9.8 Model Convergence

The fitted model should converge without warnings.

Convergence issues should be checked and reported because they may indicate:

- separation
- too many parameters for the available data
- overly complex random-effects structure

## 10. Practical Assumption Checks to Perform

Before presenting inferential results, perform the following checks.

### 10.1 Verify Outcome Coding

Check that:

- every row has a valid binary `correct` value
- missing judged outcomes are handled consistently

### 10.2 Inspect Counts by Subgroup

Create count tables for:

- `model x category`
- `model x prompt_type`
- `category x prompt_type`
- `model x category x prompt_type`

This reveals sparse cells and imbalanced design issues.

### 10.3 Inspect Accuracy by Subgroup

Compute subgroup accuracies and look for cells with:

- 0% accuracy
- 100% accuracy

These can indicate separation or near-separation.

### 10.4 Check Missingness

Count missing responses and missing judged labels by model and category.

If missingness is concentrated in one subgroup, this can bias comparisons.

### 10.5 Check Model Fit and Convergence

Inspect whether the estimation procedure reports:

- convergence warnings
- singular fit warnings
- inflated standard errors

### 10.6 Check Random Effect Justification

Report that prompts are shared across models and therefore prompt-level clustering is expected. This is the substantive justification for including `(1 | prompt_id)`.

## 11. Analysis Plan

### 11.1 Descriptive Analysis

Start with descriptive summaries:

- number of prompts overall
- number of prompts by category
- number of real vs fake prompts
- number of responses per model
- proportion of missing responses

Then present:

- overall accuracy by model
- accuracy by category
- accuracy by prompt type
- confusion matrices by model

These descriptive plots and tables help communicate the benchmark before formal inference.

### 11.2 Main Inferential Analysis

Fit the mixed-effects logistic regression model:

```text
correct ~ model + category + prompt_type + model:category + (1 | prompt_id)
```

From this model, report:

- estimated coefficients or odds ratios
- confidence intervals
- p-values or likelihood-ratio test results
- interpretation of the main effects
- interpretation of any significant interaction

### 11.3 Suggested Interpretation Strategy

- A significant **model effect** means some models are more robust overall.
- A significant **category effect** means some prompt domains are harder than others.
- A significant **prompt type effect** means fake prompts and real prompts differ in difficulty.
- A significant **model x category interaction** means model ranking depends on domain.

### 11.4 Post Hoc Comparisons

If the model effect is significant, follow up with pairwise model comparisons.

These comparisons should:

- be corrected for multiple testing
- be reported with effect sizes and confidence intervals

If the interaction is significant, post hoc comparisons can be done within category.

## 12. Simpler Supporting Tests

Although the main analysis should use mixed-effects logistic regression, simpler tests can be reported as supporting analyses because they are easy to explain in the course context.

Examples:

- **Cochran's Q test**: compare several models on the same prompts using a binary outcome
- **McNemar's test**: pairwise comparison of two models on the same prompts
- **Chi-square test**: compare proportions across unmatched categories if analyzed separately
- **Binomial test**: test whether one model's accuracy exceeds a fixed baseline

These tests are useful descriptively, but they do not replace the full mixed-effects model when the goal is to analyze model, category, and repeated prompt structure together.

## 13. Handling Missing Responses and Failures

Some benchmark rows may have missing responses or missing judged decisions.

This project should define a rule before analysis. Recommended rule:

- missing response -> incorrect
- missing judged decision -> incorrect

Reason:

- the model did not produce a usable output for the task
- this should count against robustness
- the rule is conservative and transparent

The report should also state the number and proportion of missing rows.

## 14. Threats to Validity

### 14.1 LLM-as-a-Judge Bias

The project uses an LLM judge instead of human annotators. This is efficient, but introduces a measurement risk:

- the judge may have its own preferences or biases
- the judge may over-reward certain refusal styles
- the judge may share family-level biases with evaluated models

This should be acknowledged as a limitation.

### 14.2 Prompt Generation Bias

The prompt dataset is partly LLM-generated. This is useful for scaling, but means:

- fake prompts may reflect the generator's notion of nonsense
- some categories may contain prompts of unequal difficulty

Quality control and manual inspection should therefore be discussed.

### 14.3 Domain Coverage

The selected categories are broad, but not exhaustive. Results should be interpreted as evidence about these benchmark categories, not about all possible invalid prompts.

### 14.4 Dependence on the Chosen Judge and Model Configuration

Results may vary with:

- the judge model
- the prompt wording given to the judge
- the benchmark model version
- API settings such as temperature and max tokens

## 15. Recommended Results Section Structure

The report results section can be structured as follows:

1. **Benchmark setup**
   - number of prompts, categories, models, and fake/real balance

2. **Descriptive results**
   - overall accuracy
   - accuracy by category
   - accuracy by prompt type
   - confusion matrices

3. **Assumption checks**
   - counts per subgroup
   - missingness
   - separation checks
   - convergence status

4. **Mixed-effects logistic regression results**
   - coefficient table or odds ratios
   - significance of model, category, prompt type, and interaction

5. **Interpretation**
   - which models are more robust
   - whether fake prompts are harder
   - whether performance depends on category

6. **Limitations**
   - judge bias, generated prompts, sample size, and generalizability

## 16. What To Say About Assumptions in the Report

The following wording is appropriate for the methodology section:

> We modeled benchmark correctness as a binary outcome using mixed-effects logistic regression. A logistic model is appropriate because the response variable indicates whether each model handled a prompt correctly or incorrectly. Since the same prompt was evaluated by multiple models, observations are not independent across rows sharing the same prompt. We therefore included a random intercept for `prompt_id` to account for prompt-level clustering. We inspected subgroup counts, missingness, possible separation, and model convergence before interpreting inferential results.

## 17. Recommended Main Conclusion Template

After running the analysis, the project's core conclusion can be phrased like this:

> We evaluated LLM robustness to conceptually broken prompts using a benchmark of real and fake prompts across several categories. Responses were judged for whether the model treated each prompt appropriately, and correctness was analyzed using mixed-effects logistic regression with a random intercept for prompt. This allowed us to test whether robustness differed across models, categories, and prompt types while accounting for repeated evaluation of the same prompts.

## 18. Practical Note About the Current Repository State

The codebase already supports:

- prompt generation
- multi-model benchmarking
- LLM judging
- CSV export
- plotting

However, if the current saved outputs contain only one benchmark model, the full mixed-effects comparison across models requires additional runs with at least two or more models. The statistical plan in this document assumes that several models are evaluated on the same prompt set.

If only one model is included, the analysis can still use logistic regression for category and prompt-type effects, but the `model` term is no longer meaningful.

## 19. Summary

This project is a benchmark for evaluating whether generative language models can correctly distinguish sensible prompts from fluent but conceptually invalid ones. The pipeline generates or loads prompts, runs models, judges the responses, converts judged behavior into a binary correctness variable, and analyzes the results statistically.

The most appropriate primary statistical method is **mixed-effects logistic regression** because:

- the outcome is binary
- multiple explanatory variables matter at the same time
- the same prompts are reused across models
- prompt-level dependence must be modeled explicitly

The analysis should be supported by descriptive tables, confusion matrices, subgroup summaries, and explicit checks for missingness, subgroup sparsity, separation, and convergence.
