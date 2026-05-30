# Machine Resources

Accept flexible machine descriptions. Prefer `machines.yaml` when available:

```yaml
machines:
  - name: node_a
    host: n1
    gpus: 8
    gpu_memory_gb: 80
    workdir: /mnt/shared/project
    env:
      NPROC_PER_NODE: 8
  - name: node_b
    host: n2
    gpus: 4
    gpu_memory_gb: 80
    workdir: /mnt/shared/project
```

If no machine file is provided:

- assume local-only run
- generate detection for GPU count
- ask for machine list before creating SSH scripts

## Shared Filesystem

Record whether all machines can see the same project path. If not, scripts must include sync/copy instructions or avoid SSH generation.
