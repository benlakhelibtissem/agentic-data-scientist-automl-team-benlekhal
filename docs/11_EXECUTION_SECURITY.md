# Execution Security

Generated code is untrusted. Do not run it with unrestricted access to the host, credentials, network, or personal files.

Recommended controls: isolated container/worker, non-root user, read-only base filesystem, dedicated temporary workspace, CPU/memory/time limits, process-count limits, network disabled unless explicitly required, restricted mounts, output-size limits, and cleanup after execution.

Never pass API keys into generated-code environments. Validate file paths and reject path traversal. Log commands and artifacts without logging secrets. Treat subprocess execution as a development fallback, not equivalent to a hardened sandbox. Document exactly which controls are active in each experiment.
