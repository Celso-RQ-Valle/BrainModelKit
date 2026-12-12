# BrainModelKit documentation

Start with the [Spark journey](modeling-journeys.md#spark-guide) or
[pandas journey](modeling-journeys.md#pandas-guide). Both move from installation to model
lifecycle; their parameters and algorithms are not interchangeable.

Look up argument types, required inputs, defaults and result schemas in the [public API reference](api-inputs.md).

| Stage | Practical guide | Detailed reference |
| --- | --- | --- |
| Install and diagnose | [Setup](setup.md) | [Compatibility and release checks](release-readiness.md) |
| Prepare data | [Runnable walkthroughs](../examples/journey/README.md) | [Standalone simulations](standalone-examples.md) |
| Validate provider returns | [Simulated example](../examples/external_validation.py) | [External validation](external_validation.md) |
| Build features | [Temporal catalog](temporal.md) | [Boundaries and scale](temporal.md#temporal-semantics) |
| Feature selection | [Cost and purpose comparison](selection-costs.md) | [All seventeen method guides](feature_selection.md#api-quick-reference) |
| Train | [Backend examples](../examples/journey/README.md) | [Models, parameters, outputs](training.md) |
| Cross-validation | [Fold strategies](model_selection.md) | [Validation design](journey-validation.md) |
| Optimize hyperparameters | [Leakage-aware alternatives](journey-validation.md) | [CV](model_selection.md), [Traditional search](optimization.md#minimal-search), [feasibility-first search](optimization.md#optional-constraint), [model search spaces](models.md) |
| Evaluate | [Metric examples](evaluation.md) | [Aliases, scalar KS, undefined cases](evaluation.md#public-alias-and-scalar-utility) |
| Calibrate, align scores, explain | [Runnable probability workflows](probability-workflow.md#install-and-run) | [Contracts, APIs and support matrix](probability-workflow.md) |
| Analyze segments | [Cube interpretation](evaluation.md#interpreting-segment-results) | [Cube schemas](evaluation.md#output-conventions) |
| Save, load, score | [Runnable lifecycle](../examples/journey/README.md) | [Formats](training.md#model-formats), [loaders](training.md#loading-trained-models), [MLflow](training.md#mlflow) |
| Troubleshoot | [Environment checks](setup.md#environment-doctor) | [Windows](setup.md#spark-on-windows), [Spark limits](setup.md#spark-scalability-limits), [migration](training.md#migration-and-compatibility) |
| Contribute | [Contributing](../CONTRIBUTING.md) | [Project reference](project.md) |

For previous README topics, use the [content move map](navigation.md).
