# Execution and Multi-Stage Verification

## Execution
Each plan is decomposed into subtasks. Independent subtasks may execute in parallel; dependent subtasks must wait for required artifacts. Capture generated code, stdout/stderr, exit status, runtime, resource use, and artifact paths.

## Verification
Implement the paper's stages as explicit gates and preserve the precise criteria from the paper/appendix. At minimum, the project should distinguish:
- Request validity: is the user's objective actionable and constraints understood?
- Implementation validity: does generated code implement the intended pipeline and satisfy constraints?
- Execution/result validity: does it run, produce expected artifacts, and meet task-specific evaluation requirements?

A failed gate must return structured feedback to the responsible agent and trigger a bounded repair attempt. Prevent infinite loops; log retry count and final disposition. A successful Python process alone does not prove a valid model or deployment.
