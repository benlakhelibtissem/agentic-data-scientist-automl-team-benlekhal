# Agents and Orchestration

The paper describes a manager coordinating specialized LLM agents. Implement roles as explicit contracts, not just labels in prompts.

For each role define: input schema, output schema, allowed tools, success criteria, timeout/retry policy, and trace/log fields. The exact role names and division of work should follow the paper and its appendix prompts.

A practical decomposition includes task/request interpretation, data/resource discovery, preprocessing, model/architecture design, training/evaluation, and integration. Do not assume this illustrative list exactly matches every paper prompt; check the paper appendix.

Parallelize only independent subtasks. Use dependency edges for operations that require prior outputs. Persist agent outputs and failures so runs can be replayed and compared.
