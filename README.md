# Local AI Bench

An English hardware reference for running language models locally. Each **Measured** speed comes from three recorded runs on identified hardware. Failed attempts retain their runtime evidence. **Estimated** figures use published architecture or device specifications and an explicit model of memory or speed. Visit [Local AI Bench](https://lilhwang.com/) or browse the [public repository](https://github.com/catcatdo/localai-bench-site).

## Run on Apple silicon

Install Python 3.13, Homebrew Ollama, and llama.cpp. Use an isolated virtual environment.

```sh
brew install llama.cpp
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/serve-ollama.sh
```

Keep the private daemon running in one terminal. It serves only loopback port 11541 and keeps all its blobs under `.cache/ollama`. The separate production Ollama service at 11434 and ComfyUI at 8188 are observed for activity. A queued or running job pauses the next measurement. Plug in the Mac and close or pause your own unrelated GPU workloads before starting. The runner does not control those applications.

```sh
source .venv/bin/activate
python bench.py --models models.yaml --backends llamacpp,mlx,ollama --resume
python export.py
python scripts/validate.py --gate
```

Choose `--prompts 512` for a short pass or `--only qwen3-0-6b --backends ollama` for a single model. The default tests 512, 4,096 and 16,384 input tokens, each with 128 output tokens and one sequence. Use `--cleanup` to reclaim only the selected variant's project-local weights after its workloads finish. The default retains weights. The 10 GB disk reserve, model context limit, and host capacity preflights can defer a selection. A preflight skip is logged and never published as an observed OOM. Supply `--power` only with authorization for `sudo -n powermetrics`; CPU and GPU samples are summed in watts, and unavailable values stay null.

On macOS, a download larger than the immediately free space can proceed when Foundation reports sufficient capacity for nonessential storage. In that case the runner reserves 10 GB of real disk blocks in its private cache for the duration of the download. The operating system releases the reservation when the file closes, including on process exit. [Apple storage capacity reference](https://developer.apple.com/documentation/foundation/urlresourcekey/volumeavailablecapacityforopportunisticusagekey)

On the first test host, a macOS user LaunchAgent starts the catalog run at 22:00 local time. It finishes the workload in progress at the 07:00 cutoff and resumes outstanding combinations during the next window. It releases project-owned weights after each variant, validates the journal, builds the site and pushes new data to the production repository. Once the catalog finishes, the campaign marker prevents repeating it without a catalog change. The Mac must be awake and the user session logged in when the job can run. Check `results/campaign.log` and `results/bench.log` for progress.

The large-model campaign can be resumed independently with `python scripts/phase2.py --publish` while the private daemon is running. Use `--list` to see the pinned priority order. Large models run first, followed by the catalog’s 14B class and smaller models. Completion applies to each model, backend, actual weight format and prompt length. A download or disk-capacity preflight failure does not establish model fit.

## Measurement protocol

- One discarded warm-up, three separately timed repetitions and ten seconds between runs. A process lock prevents concurrent benchmark drivers. Ollama unloads the model after each request, MLX exits its worker, and llama.cpp uses short-lived processes. File-system caches may be warm.
- **Ollama** uses raw non-streaming generate requests, a deterministically sized English passage and writing instruction (protocol 2; the original protocol 1 pilot repeats a single word), and the API's observed counts and nanosecond durations. The prompt token count is calibrated for the tokenizer. Cached input, short generation and mismatched counts invalidate a test. The matched-window campaign configures input plus 128 positions on all three engines: 640, 4,224 and 16,512. Earlier Ollama and MLX observations use 8,192 for the two shorter workloads and 32,768 for the longest. Pass `--context-policy legacy` to reproduce those windows. Each row records its requested window; engines can pad allocations internally. Time to first token is unavailable from this endpoint. Load time is the engine's reported duration. When the private daemon reports residency after generation, the raw sample retains the total and GPU-resident byte counts from its process endpoint.
- **llama.cpp** reports a prefill test from an empty cache and a separate generation test with a pre-populated cache at exactly the requested prompt depth. A conventional standalone `tg128` would measure decoding at zero depth. Prefill uses a context of the prompt length and decode requests prompt length plus 128. The record's context is the requested decode context; runtimes can internally pad their allocation. Built-in preliminary warm-up is disabled because the driver handles it.
- **MLX** uses a fresh process for model load and `stream_generate` on an exact-length token array. EOS termination is disabled for the fixed-length decode test. TTFT starts after the weights are loaded, and memory uses the MLX peak-allocation counter. The configured KV limit is an upper bound, not a claim about preallocated physical memory.
- Primary throughput and peak memory are the medians of the three timed runs. The export also includes arithmetic means, sample standard deviations and the largest observed memory peak, in decimal GB. Earlier runs were reaggregated from their original samples. MLX allocator peaks and sampled runner RSS (50 ms interval) cover different resources. These memory figures should be compared within their measurement method. Unavailable values are JSON null.
- The weight identity is the actual file SHA-256 (first 12 characters on site records). Multi-shard weights have a deterministic SHA-256 of the sorted file/digest/size manifest; full per-shard hashes appear in raw evidence. The website export calculates effective file bits per parameter from measured file size and the current sourced model parameter count, including format metadata. Historical raw records retain the original backend or catalog denominator. Model labels may use vendor-rounded parameter counts.
- `results/raw/<id>.json` is authoritative and includes the native samples, discarded warm-up, device, runtime version and thermal snapshots. The cumulative journal and static export are rebuilt after an interrupted run. A fresh run without `--resume` creates a new independent series. The current export selects the latest attempt at each equivalent workload. The complete export in `data/attempts.json` includes independent repeats and diagnostic errors. The phase 2 campaign records queue availability before warm-up. An idle ComfyUI queue can still have resident allocations. A generic process crash has status error unless the backend supplies an identifiable memory failure.

## Website and deployment

```sh
npm --prefix site ci
npm --prefix site run build
npm --prefix site run dev
```

The Astro build reads the repository's data directory. For Cloudflare Pages Git integration select this repository, set the production branch to `main`, leave the root at the repository root, set the build command to `npm --prefix site ci && npm --prefix site run build`, and publish `site/dist`. The production origin is `https://lilhwang.com`. Use `SITE_URL` to build for a different origin. Never commit Wrangler credentials or third-party publisher identifiers. Site options are documented in `site/.env.example`.

## Coverage and future submissions

Hardware and model specifications link to their publishers. An unavailable price, parameter count or memory-bandwidth figure remains null. Catalog inclusion is independent of completed measurement. GitHub Issues can be used to propose or correct configurations. A future community intake would accept the public runner's result JSON with its manifest and raw samples, validate it, and add the **Community** designation after review. New model releases can have estimated pages before a local run is available.
