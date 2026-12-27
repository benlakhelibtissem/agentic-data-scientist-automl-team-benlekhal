# Architecture

## Paper-level stages
### 1. Initialization
The user supplies a natural-language task and constraints. The manager coordinates request verification; invalid or underspecified requests are clarified before planning.

### 2. Planning
The prompt/task information is normalized. RAP uses retrieved knowledge and the LLM's internal knowledge to produce multiple candidate end-to-end plans. Each plan is decomposed into dependent/independent subtasks.

### 3. Execution
Specialized agents solve assigned subtasks. Independent work can run concurrently. Outputs are assembled into a coherent ML pipeline and executable code.

### 4. Multi-stage verification
Verification checks the request and generated/executed solution. Failures should produce actionable feedback for repair rather than silently accepting broken code.

## TeamX implementation map
The current repository contains `src/model.py`, `backend/`, benchmark/evaluation scripts, notebook(s), configs, and results. Map each paper stage to concrete functions and tests in `13_PAPER_TO_CODE_MAP.md` before claiming equivalence.

## Target orchestration graph
Request → Request verification → Task/Prompt analysis → Retrieval → Candidate plans → Plan selection/decomposition → Parallel specialist workers → Integration/code generation → Execution verification → Constraint/performance verification → Repair loop → Artifact/deployment output.

The graph must persist state, retries, errors, selected plan, subtask outputs, and verification decisions so experiments can be audited.
