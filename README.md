# Local AI Bench

An English hardware reference for running language models locally. Each **Measured** speed comes from timed runs on identified hardware. Protocol 5 records the median and range of five repetitions. Failed attempts retain their runtime evidence. **Estimated** figures use published architecture or device specifications and an explicit model of memory or speed. Visit [Local AI Bench](https://lilhwang.com/) or browse the [public repository](https://github.com/catcatdo/localai-bench-site).

## Run on Apple silicon

Install Python 3.13, Homebrew Ollama, and llama.cpp. Use an isolated virtual environment.

```sh
brew install llama.cpp
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/serve-ollama.sh
```

Keep the private daemon running in one terminal. It serves only loopback port 11541 and keeps all its blobs under `.cache/ollama`. The runner temporarily stops the managed ComfyUI LaunchAgent after its queue drains and unloads any loaded models from the normal Ollama service on port 11434 with `keep_alive: 0`. It restores ComfyUI after measurement if it was previously running. The private model store and normal Ollama store are separate.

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

### Paired 120B trials

For the Ollama MXFP4 retest, use `python scripts/run_120b.py --variant ollama/MXFP4 --authorize --publish`. The revised queue requests 57,344 MiB first, restores the saved value, and repeats the three prompts at the automatic limit. An already staged encoding can finish first when its files occupy the space needed for Ollama. Each new observation separates `comfyui_before` (before setup) from `comfyui_during`. The latter records offline status only after checks of the endpoint, listener, LaunchAgent, and server process around the samples.

Run `python scripts/run_120b.py --authorize --publish` on the Mac to use the native administrator dialog when needed. The wrapper checks for 70 GB of physically available storage before downloading one pinned encoding. It runs the automatic profile (the saved sysctl value must be 0) and the 57,344 MiB profile against those weights, verifies restoration and removes the private weights. A process watching the wrapper's lifetime restores the original value after interruption. The elevated wired allowance can reduce memory available to macOS and other apps and cause memory pressure or stalls. Metal's recommended working-set size is recorded separately from an observed memory failure. The log in `results/120b-conditions.log` records free bytes, setting changes, restoration and cleanup.

## Measurement protocol

- Protocol 5 discards one warm-up, measures five repetitions, and waits 30 seconds after each sample. The new campaign checks AC power, Low Power Mode, competing processes, the ComfyUI service, the other Ollama models, and the active GPU memory limit. Each timed run includes its before-and-after observations. A competing workload or change of profile defers the trial. Earlier protocols used three repetitions and 10-second cooldowns.
- All three runtimes receive the same versioned English passage for a given model and input size. The first verified workload calibrates its word count to the tokenizer. Subsequent runs verify that count, its SHA-256 and the observed input and output token lengths. The default windows for 512, 4,096 and 16,384 input tokens plus 128 output tokens are 640, 4,224 and 16,512. Older 8,192- and 32,768-token windows are labeled separately. Tokenizers can require different passage lengths for different models.
- **Ollama** runs raw requests on the private daemon with temperature 0 and seed 42. It unloads after each request and uses native nanosecond timing counters. Verified cached input and incomplete generation invalidate the workload. The sample also captures runner RSS and Ollama-reported GPU residency when available.
- **llama.cpp** uses a fresh, single-slot `llama-server` on a private Unix socket for each repetition. It tokenizes the fixed passage, sets temperature 0, requests 128 tokens, and records the completion endpoint's observed throughput and the server's sampled peak RSS. Historical `llama-bench` rows used synthetic prefill and depth-based decode timing. Those measurements retain their original protocol.
- **MLX** starts a fresh `mlx-lm` process per repetition, explicitly selects the temperature-0 argmax sampler, and records native prefill, decode and peak allocator bytes. The timer for time to first token covers the generation call up to its first output. MLX allocator peaks and sampled process RSS describe different memory counters.
- The headline value is the median of the timed samples. Protocol 5 also records the minimum, maximum, arithmetic mean and sample standard deviation for available metrics. The displayed decode spread is `100 × max(median − min, max − median) / median`. A value above 5% remains visible. Independent remeasurement drift compares separate series and has its own denominator. Older records retain their three-run statistics.
- `results/raw/<id>.json` contains the native observations, warm-up, timestamp, thermal checks and per-file SHA-256. The website identifies weights by the first 12 hash characters. Multi-shard weights use a deterministic digest of the sorted file manifest. The journal and exports can be rebuilt from these records. `data/attempts.json` includes all attempts. The latest-workload export separates verified memory profiles, prompt/context budgets and repeat counts. Only explicit memory-allocation failures are classified as OOM.

## Website and deployment

```sh
npm --prefix site ci
npm --prefix site run build
npm --prefix site run dev
```

The Astro build reads the repository's data directory. For Cloudflare Pages Git integration select this repository, set the production branch to `main`, leave the root at the repository root, set the build command to `npm --prefix site ci && npm --prefix site run build`, and publish `site/dist`. The production origin is `https://lilhwang.com`. Use `SITE_URL` to build for a different origin. Never commit Wrangler credentials or third-party publisher identifiers. Site options are documented in `site/.env.example`.

## Coverage and future submissions

Hardware and model specifications link to their publishers. An unavailable price, parameter count or memory-bandwidth figure remains null. Catalog inclusion is independent of completed measurement. GitHub Issues can be used to propose or correct configurations. A future community intake would accept the public runner's result JSON with its manifest and raw samples, validate it, and add the **Community** designation after review. New model releases can have estimated pages before a local run is available.
