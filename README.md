# ZIP Skills Chat

A local chatbot that keeps a small model loaded and selects LoRA skills from a ZIP archive.

- [offline_chat.py](offline_chat.py) handles the terminal chat, skill selection, and conversation history.
- [adapter_zip.py](adapter_zip.py) loads adapters from ZIP entries on demand.
- [adapter_worker.cpp](adapter_worker.cpp) runs inference and swaps adapters inside one llama.cpp process.
- [distill_examples.py](distill_examples.py) and [distill_zip.py](distill_zip.py) build and evaluate learned skills.
- [measure_chat_speed.py](measure_chat_speed.py) measures first-token latency, generation speed, and skill switching.
- [distilled-skills.zip](distilled-skills.zip) contains the two trained skills, [results](results/) contains the reports, and [simulated-pc-chat-speed.json](results/simulated-pc-chat-speed.json) contains the latest VM benchmark.

The source can be viewed on this Mac in Antigravity. To run the packaged version, use the [Linux x86-64 starter kit with benchmark](zip-chat-speed-linux-x64.tar.gz) and the [separate base model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf).

## Indexed ZIP for GGUF models

This prototype packages a GGUF as a ZIP archive containing independently compressed pieces. The reader uses the ZIP directory to find the pieces that cover a byte range. The default piece size is 4 MiB, and each piece uses Zstandard at level 3.

## Run it

Use Python 3.14 or later with Zstandard support. Run these commands from the directory containing `model_archive.py`, and replace `/path/to/model.gguf` with your model's path.

```sh
python3 model_archive.py bench /path/to/model.gguf
python3 model_archive.py pack /path/to/model.gguf model.indexed.zip
python3 model_archive.py read model.indexed.zip 0 64 > header.bin
```

`read` takes an offset and length in bytes. `bench` emits JSON and deletes its temporary archives when it finishes. Allow scratch space roughly equal to the model's size. Use `--scratch` to select a different directory or `--chunk-mib` on `bench` and `pack` to change the chunk size.

## First run

The test used an existing **2.02 GB Llama 3.2 GGUF** from Ollama on an Apple Silicon Mac. It compared the plain file with a single-entry Deflate ZIP (level 6) and a ZIP of 4 MiB Zstandard chunks (level 3).

| Packaging | Size in bytes | Pack | Stream and verify all bytes | Read and verify 1 MiB from the middle |
| --- | ---: | ---: | ---: | ---: |
| Plain GGUF | 2,019,377,376 | — | 0.76 s | 0.38 ms |
| Single-entry ZIP | 1,983,726,033 | 28.43 s | 4.01 s | 1.71 s |
| Indexed ZIP | 1,981,579,785 | 1.92 s | 1.75 s | 1.57 ms |

Both archives reproduced the model's SHA-256 and matched byte-range checks at the start, middle, and end. The indexed ZIP saved 1.87% versus the plain file. Its main advantage in this run was access to individual ranges compared with a single compressed entry.

These are single-run local timings with no cache flush. The full-stream test reads, decompresses where applicable, and hashes the bytes without writing a restored GGUF. The two archives also use different codecs, so the comparison measures the two packaging choices together.

## Run inference inside a Linux guest

Use Ubuntu 26.04 with Python 3.14, FUSE enabled, and a CPU build of `llama-server` for the guest architecture. The test used Lima with Apple's Virtualization framework, four vCPUs, 6 GiB of RAM, and a 24 GiB virtual disk. The [Lima VZ guide](https://lima-vm.io/docs/config/vmtype/vz/) covers VM setup.

Inside the guest, stage the scripts in one directory and copy the inputs to the guest's local disk. Keep the plain GGUF, both archives, and their tested extraction location on the same filesystem. Use an absolute path to a local model in the first command below.

```sh
sudo apt-get install fuse3 python3-pyfuse3 libgomp1
mkdir inputs
cp /path/to/model.gguf inputs/model.gguf
python3 -m zipfile -c inputs/single.zip inputs/model.gguf
python3 model_archive.py pack inputs/model.gguf inputs/indexed.zip
python3 bench_inference.py /path/to/llama-server inputs > inference.ndjson
```

The benchmark starts a fresh `llama-server` for each case and rotates the order across three trials. It forces memory mapping, disables model warmup, and requests 32 tokens from a fixed prompt at temperature zero. The output includes setup time, first streamed text latency, decode speed, peak server RSS, peak FUSE process RSS where applicable, and the SHA-256 of the generated text.

To mount the archive by itself, start the reader in one terminal. Open `mounted/model.gguf` from another terminal. Unmount it with `fusermount3 -u mounted` when finished.

```sh
mkdir mounted
python3 mount_gguf.py inputs/indexed.zip mounted
```

## Guest results

The same 2.02 GB Llama 3.2 GGUF ran in an Ubuntu 26.04.1 ARM64 guest on an Apple M5 Pro. The inference process was `llama-server` build b13045 running directly in the guest. The mounted file was memory-mapped and its full SHA-256 matched the original.

| Packaging | Launch to first text | Request to first text | Decode | Peak server RSS | Peak mount RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain GGUF | 1.958 s | 0.134 s | 55.05 tok/s | 4,077.5 MiB | — |
| Single-entry ZIP, unpacked at launch | 8.509 s | 0.135 s | 54.43 tok/s | 4,074.3 MiB | — |
| Indexed ZIP, mounted read-only | 3.512 s | 0.136 s | 55.66 tok/s | 4,079.2 MiB | 123.6 MiB |

Values are medians of three trials per format. All nine runs generated identical text. The indexed archive cut **5.0 seconds** from launch to first text compared with unpacking the ZIP at launch. The plain GGUF reached first text **1.55 seconds** sooner than the indexed archive.

Launch timing starts inside an already booted guest with all inputs on its virtual disk. The script asks Linux to drop cached pages for each source file before running. Host and virtual-disk caches can still affect the timings. The fresh ZIP extraction writes to the guest filesystem and the timing does not require a durability flush. Process RSS does not measure the guest's total memory use. Full per-trial values are in [inference-results.ndjson](results/inference-results.ndjson).

## Simulate a computer with limited memory and disk bandwidth

This example caps the benchmark, inference server, FUSE process, and their charged file cache together. CPU weight repacking is disabled to avoid allocating a second copy of the weights. The benchmark uses a short context, four generated tokens, and up to two decompressed chunks in the FUSE cache.

Run this from the directory containing the scripts and inputs inside the guest. Set the block device and CPU IDs to match the guest.

```sh
for layout in plain indexed; do
  sudo systemd-run --quiet --wait --pipe --collect \
    --uid="$(id -u)" --working-directory="$PWD" \
    --property=MemoryMax=640M --property=MemorySwapMax=0 \
    --property=AllowedCPUs=0-1 --property='IOReadBandwidthMax=/dev/vda 200M' \
    python3 ./bench_inference.py /path/to/llama-server inputs \
      --layouts "$layout" --trials 1 --tokens 4 --ctx-size 256 \
      --cache-chunks 2 --threads 2 --no-repack
done
```

On the same Apple Silicon guest, both layouts ran the 2.02 GB model under the 640 MiB cap with zero swap and produced the same four tokens.

| Packaging | Launch to first text | Decode | Total guest disk reads |
| --- | ---: | ---: | ---: |
| Plain GGUF | 31.88 s | 0.09 tok/s | 12.86 GB |
| Indexed ZIP | 40.28 s | 0.07 tok/s | 17.18 GB |

Total reads include model load, prompt processing, and generation. These single runs used a modern CPU with two vCPUs available to the inference workload and a 200 MB/s block-device read cap. They simulate resource limits, with the CPU architecture, firmware, and virtual disk behavior of the Apple Silicon guest. Full counters are in [constrained-results.json](results/constrained-results.json).

## Hot-swap small model adapters from ZIP

This experiment keeps one 491 MB Qwen2.5-0.5B-Instruct Q4_K_M base model open in a native llama.cpp process. It attaches one LoRA adapter at a time. When the skill changes, the Python driver decompresses the requested ZIP entry into a Linux RAM-backed file. The worker detaches and frees the old adapter, then attaches the new one from the RAM-backed file. Each request clears the previous prompt state, including when the adapter stays loaded.

Use the exact Qwen checkpoint specified by the adapter publisher, plus the FFmpeg and ImageMagick GGUF adapters. In the guest commands below, save the files as `base.gguf`, `ffmpeg.gguf`, and `imagemagick.gguf` in the working directory. [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) · [Adapter model card](https://huggingface.co/wexare/command-loras)

Use matching llama.cpp C API headers and Linux CPU binaries from build b13045. Place the source tree under `llama.cpp-b13045` and its compiled shared libraries under `llama-b13045`. [llama.cpp build b13045](https://github.com/ggml-org/llama.cpp/releases/tag/b13045)

```sh
llama_lib="$PWD/llama-b13045"
g++ -std=c++17 -O2 -Wall -Wextra \
  -I llama.cpp-b13045/include -I llama.cpp-b13045/ggml/include \
  adapter_worker.cpp -L "$llama_lib" -Wl,-rpath,"$llama_lib" \
  -lllama -lggml -o adapter_worker
python3 adapter_zip.py pack adapters.zip ffmpeg.gguf imagemagick.gguf
python3 adapter_zip.py bench ./adapter_worker base.gguf "$llama_lib" adapters.zip
```

The benchmark runs two base-model prompts, loads FFmpeg, reuses it, switches to ImageMagick, reuses it, and switches back to FFmpeg. It emits the commands as text for inspection. The response checks look for expected command fragments.

In two trials, each adapter switch read about 5.42 MB of compressed data and took 20–22 ms to decompress and attach. Repeated requests with the active adapter read zero additional ZIP bytes. The complete adapted responses took 0.54–0.64 s after the base model was ready. Each trial used one worker PID for all seven requests. Both adapted tasks passed the checks every time, including after switching back. Both base-model prompts missed the expected command fragments. This is a functional check on two prompts.

The Linux guest limited the workload to two vCPUs, 768 MiB, no swap, and 200 MB/s block reads. The second trial requested eviction of the base and ZIP from the guest's page cache before launch. Its cgroup peaked at 585 MiB including charged file cache. Archive pages could still be cached by read-ahead during the trial, so the swap timing describes this VM and storage setup. [Adapter benchmark results](results/adapter-results.json)

## Train a ZIP skill library from a teacher model

The library contains two learned adapters, one for routing support requests and one for labeling incident priority. The teacher sees the rules and labels examples with descriptive category names. The script maps those categories to the internal codes. The student sees a short instruction and learns the accepted codes in separate LoRA training runs. The evaluation set contains hand-labeled messages excluded from teacher labeling and student training.

Run a Qwen Instruct teacher with `llama-server` on port 19879. Use the MLX checkpoint `mlx-community/Qwen2.5-0.5B-Instruct-4bit` for training and the pinned Qwen Q4_K_M GGUF listed above for evaluation. Generate the datasets with `distill_examples.py`. The script records teacher disagreements and excludes them from training and validation.

```sh
python3 distill_examples.py data
cat > lora.yaml <<'YAML'
lora_parameters:
  rank: 8
  dropout: 0.0
  scale: 4.0
  keys: [self_attn.q_proj, self_attn.v_proj, mlp.down_proj]
optimizer_config:
  adam:
    eps: 0.00001
YAML
for skill in routing priority; do
  mlx_lm.lora --config lora.yaml --model /path/to/mlx-student --train \
    --data "data/$skill" --adapter-path "$skill-adapter" --mask-prompt \
    --num-layers 16 --batch-size 2 --iters 240 --learning-rate 0.00009 \
    --max-seq-length 128 --save-every 60 --steps-per-eval 30 --val-batches 2 --seed 17
done
python3 distill_zip.py pack distilled-skills.zip routing-adapter priority-adapter \
  --teacher "Qwen Instruct checkpoint used to label the examples"
```

The pack command needs MLX and GGUF's Python library. It converts the three supported Qwen projection types from the training configuration into GGUF adapters and records the expected base checkpoint in the ZIP manifest. Use the worker built in the previous section to evaluate the ZIP inside Linux.

```sh
python3 distill_zip.py eval ./adapter_worker base.gguf "$llama_lib" distilled-skills.zip data
```

### Results

The teacher was the 1.12 GB Qwen2.5-1.5B-Instruct Q4_K_M checkpoint. Its labels agreed with 69 of 75 training and validation references. The two LoRAs used 57 accepted training rows and 12 validation rows. The finished library is a 4.04 MB ZIP and needs the separate 491 MB student GGUF. [Qwen teacher checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/dd26da440ef0330c47919d1ecae0966d24022222/qwen2.5-1.5b-instruct-q4_k_m.gguf)

| Skill | Base | Base with rules in prompt | ZIP adapter |
| --- | ---: | ---: | ---: |
| Support routing | 0/9 | 0/9 | 9/9 |
| Incident priority | 0/9 | 1/9 | 6/9 |

Scores require an exact code match on 18 synthetic messages. All 55 requests, including the switch-back check, ran in one worker process. Median adapter switch time was 8.11 ms across the three adapter loads. Median time to first token for the adapted requests was 180 ms after the base started. The guest workload was capped at 768 MiB and two vCPUs with no swap. Its cgroup peaked at 576 MiB. The tests measure these two short classification tasks on a modern CPU under guest resource limits. [ZIP skill library](distilled-skills.zip) · [Per-request results](results/distilled-skills-results.json)

## Test a 10 GB or 15 GB skill library

This benchmark fills a physically allocated ZIP64 archive with copies of a real adapter. It tests two trained skills through three compressed entries placed near the front, middle, and end of each large archive. The storage budget includes the 491 MB base model. The benchmark uses named lookups and rotates which entry is loaded first. It requests eviction of the model and archive from the Linux file cache before every trial.

Use the Linux worker and base model from the adapter experiment above. Replace `15` with `10` for the other storage budget or `0` for the small control.

```sh
python3 bench_large_library.py build distilled-skills.zip base.gguf library.zip --budget-gb 15
python3 bench_large_library.py bench ./adapter_worker base.gguf "$llama_lib" library.zip
```

Keep enough free disk space for the requested budget plus the runtime and operating system. The fixtures can be built and removed one at a time.

| Base plus ZIP | Adapter entries | Median ZIP index open | Median skill load | Median first token with switch | Peak charged memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.50 GB control | 3 | 0.21 ms | 7.97 ms | 184.54 ms | 584.8 MiB |
| 10.00 GB | 4,317 | 5.37 ms | 8.88 ms | 188.45 ms | 608.8 MiB |
| 15.00 GB | 6,587 | 8.58 ms | 8.14 ms | 185.18 ms | 610.9 MiB |

The three fixtures produced 54 expected responses across nine worker launches. Active-adapter reuse read no ZIP payload. Each switch extracted about 2 MB and attached the selected adapter. Across the three launches of the 15 GB fixture, the guest recorded 1.55 GB of reads in total, including three loads of the 491 MB base. The loader used the archive directory and never scanned the full payload.

The Linux VM used a modern Apple Silicon host with the workload capped at two vCPUs, 768 MiB of memory, no swap, and a 200 MB/s block-read limit. The timings cover explicit adapter selection and short classification responses. The entry counts describe the storage fixture, which contains two distinct trained adapters and thousands of repeated entries. [Full benchmark results](results/large-library-results.json)

## Run the offline chat app

The Linux x86-64 starter kit contains the CPU inference runtime and the two trained adapters. It requires Python 3.9 or later, glibc 2.38 or later, and the system libraries libstdc++ and libgomp. Download the 491 MB base model separately. [Linux starter kit](zip-chat-speed-linux-x64.tar.gz) · [Pinned base model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf)

```sh
tar -xzf zip-chat-speed-linux-x64.tar.gz
./zip-chat-linux-x64/run.sh /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

General chat runs on the base model. The app recognizes requests such as “Which support queue handles this ticket?” and “What priority should this get?” For skill prompts, put the ticket after a colon. Short follow-ups beginning with “What if” or “How about” keep the previous skill. Use `/skill routing`, `/skill priority`, or `/skill chat` to select a mode, and `/auto` to resume automatic selection. The app saves recent turns in `chat-history.json`. Use `/reset` to clear the conversation, `/quit` to exit, or `--history` to choose another history file. The prompt window retains the most recent turns that fit.

The test used a 4 GiB, two-vCPU Linux VM. The workload had a 768 MiB cap, zero swap, and a 200 MB/s disk-read cap. It ran in a network namespace with only loopback available. Its 10 GB storage budget included the base GGUF, a 9.38 GB ZIP with 4,259 adapter entries, and 128 MB reserved for the runtime. The starter kit ships the two distinct trained adapters. The large test fixture used copies for its other entries.

The ARM64 run measures native execution in the resource-limited VM. The x86-64 run uses QEMU user-mode instruction translation with the Intel Sandy Bridge CPU profile. Its timing describes the emulation, and real old-PC performance needs a physical machine test. [QEMU user-mode documentation](https://www.qemu.org/docs/master/user/main.html)

| Test | Native ARM64 VM | Emulated Sandy Bridge |
| --- | ---: | ---: |
| First-run base setup | 2.42 s | 5.98 s |
| Time to first visible token across requests | 0.17–0.76 s | 20–51 s |
| General-chat decode speed for the measured reply | 115.3 tok/s over 88 tokens | 0.62 tok/s over 12 tokens |
| Peak charged workload memory | 586 MiB | 588 MiB |

The native run verified automatic routing and priority selection, follow-up reuse with zero additional archive payload reads, manual override, a longer general reply, and correct recall after a process restart. The Sandy Bridge run selected the actual Sandy Bridge backend and returned the expected codes for both skills. Its general-chat test was capped at 12 tokens and emitted digits when asked for spelled-out numbers. The native VM passed the first-token and generation-speed targets for the tested conversation. The emulator did not meet those targets. [Transcripts and metrics](results/offline-chat-results.json)
