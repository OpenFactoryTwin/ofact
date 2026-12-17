<!-- This file was developed with AI assistance. -->
# Planning Services

Figure 1 shows where the Planning Services sit in the OFacT ecosystem.

![Planning Services in the OFacT ecosystem](../assets/imgs/ecosystem_planning_services.png)

<p class="ofact-caption">Figure 1: The Planning Services in the OFacT ecosystem.</p>

Table 1 lists the services and the question each answers.

| Service | Question | Page |
|---|---|---|
| Scenario Generation | which variants of the system are there? | [Scenario Generation](scenario_generation.md) |
| Scenario Evaluation | how good is a variant (KPIs), compared with others? | [Scenario Analytics](scenario_analytics.md) |
| Scenario Optimization | which variant is best? | [Scenario Optimization](scenario_optimization.md) |

<p class="ofact-caption">Table 1: The Planning Services.</p>

The OFacT Planning Services build upon the Digital Twin Core, providing users with powerful tools for scenario-based planning and optimization. These services enable users to create and configure multiple simulation scenarios with different parameters (**Scenario Generation**), allowing them to explore various what-if situations before making real-world decisions. Each scenario can be evaluated against defined Key Performance Indicators (KPIs), such as delivery reliability, resource utilization, throughput rates, or production costs (**Scenario Evaluation**). Here the planner systematically compare multiple scenarios side-by-side and select the option that best meets their operational objectives, significantly reducing planning time while improving decision quality.

The system leverages two core modules: the **Scenario Generation Module**, which creates alternative configurations based on user inputs or automated optimization algorithms, and the **Scenario Evaluation Module**, which provides calculated KPIs for each scenario. By combining these modules, a **Scenario Optimization** module can automate and optimize what would otherwise be a time-consuming manual planning process. Instead of relying on trial-and-error or experience-based decisions alone, planners can trust on the optimization module (e.g., a genetic algorithm).

## Example

A planner can create scenarios that modify worker availability plans to assess the impact of different shift schedules, vacation planning, or staffing levels on production performance. By simulating each configuration, the system reveals how changes in workforce availability affect delivery reliability and overall throughput, enabling data-driven staffing decisions.