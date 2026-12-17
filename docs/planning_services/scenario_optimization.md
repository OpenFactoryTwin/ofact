<!-- This file was developed with AI assistance. -->
# Scenario Optimization

The scenario optimization automates the search for a good Scenario: it generates Scenarios, simulates
them and keeps the best ones. Figure 1 shows this loop.

```mermaid
flowchart LR
    G["generate Scenarios<br/>(population)"] --> S["simulate"] --> K["evaluate KPIs<br/>lead time, delivery reliability,<br/>utilization"]
    K --> X["select, cross over,<br/>mutate"] --> G
    K --> B["best Scenario"]
```

<p class="ofact-caption">Figure 1: Optimisation loop over generated Scenarios.</p>

Version 0.2 contains a **genetic algorithm for the working times of the Resources**
(`ofact/planning_services/scenario_generation/genetic_optimizer.py`,
`ResourceAvailabilityGeneticAlgorithmOptimizer`): an individual is an availability schedule per
Resource in 15-minute slots; it is scored by the simulated lead times and delivery reliability of the
Orders and the utilization of the Resources. The best schedule is exported as Excel file.

!!! note
    The optimizer still runs the agent control version 1.
