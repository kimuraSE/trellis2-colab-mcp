# trellis2-colab-mcp

An MCP server (stdio) that turns **local images into `.glb` 3D models** with
[`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B) running on a
**Google Colab GPU** (L4 by default). It runs unattended (no Google Drive, no browser clicks),
removes backgrounds **locally with a commercially usable model**, and is built so that a
forgotten GPU session cannot keep billing you.

> 日本語のクイックガイドは [末尾](#日本語クイックガイド) にあります。

---

## What it does / does not do

| In scope | Out of scope |
| :--- | :--- |
| Take an image path on your machine (JPEG/PNG/WebP, with or without background) | Generating the 2D image (use any tool you like) |
| Cut out the background locally → transparent PNG (intermediate artifact) | Retopology, rigging, FBX conversion, Blender post-processing |
| Rent **one** Colab GPU VM per task, load TRELLIS.2 once, generate many models / retakes | Hosting models permanently |
| Download each `.glb` to the path you chose, then release the VM and verify 0 sessions | |

```
your image ──► trellis2_prepare_image (local, BiRefNet ONNX, 0 CU) ──► RGBA PNG
                                                                        │ upload
trellis2_start_session ──► Colab VM: restore/build CUDA extensions,      ▼
                           download weights from HF, load TRELLIS.2 ──► trellis2_generate (FIFO jobs)
                                                                        │ download
trellis2_stop_session ◄── verify `colab sessions` == 0  ◄────────────── your .glb
```

## Tools

| Tool | Kind | Purpose |
| :--- | :--- | :--- |
| `trellis2_prepare_image` | sync, local, free | Alpha check; BiRefNet background removal when needed → `<stem>_rgba.png` |
| `trellis2_start_session` | async job, **billable** | Allocate a Colab GPU, set up TRELLIS.2, start the on-VM idle watchdog. Refuses to rent a second VM |
| `trellis2_generate` | async job | Image → `.glb` on the running session (auto background removal, seed/texture/face-count overrides for retakes) |
| `trellis2_status` | sync, read-only | Session state, job phase, elapsed time, results, last 20 log lines, CU balance, active session count |
| `trellis2_stop_session` | sync | In-VM `runtime.unassign()` + `colab stop`, then verifies 0 active sessions |

Long operations return a `job_id` immediately; poll `trellis2_status(job_id=...)`.
Every response is compact JSON (< 10 KiB). Errors are JSON too:
`{"error": {"code": "...", "message": "...", "next_action": "..."}}`.

Typical agent flow:

1. `trellis2_prepare_image(input_path="/path/to/robot.jpg")` – optional preview of the cut-out
2. `trellis2_start_session()` → poll `trellis2_status` until `session_state` is `ready` (generate calls may be queued right away)
3. `trellis2_generate(session_id, image_path, output_path="/path/to/out/robot.glb")` → poll `trellis2_status(job_id=...)`
4. Retake: `trellis2_generate(..., seed=123, texture_size=4096, output_path=".../robot_v2.glb")`
5. **`trellis2_stop_session()`** → check `verified_zero_sessions: true`

### How it runs on the VM

Colab's preinstalled stack changes over time (December 2026: Python 3.13 / torch 2.14 / CUDA 13.0) and
drifts away from what TRELLIS.2 is built and tested with. The server therefore never uses it for
TRELLIS.2. On the VM it creates its own **pinned runtime** in a venv: Python 3.12, torch 2.8.0+cu128,
a CUDA 12.8 compiler (only when extensions must be built), flash-attn 2.8.3 (prebuilt wheel) and
`transformers<5`. A separate **inference process** in that venv keeps the model loaded. The Jupyter
kernel only orchestrates (setup, job hand-off, status, watchdog) and never imports torch.

Measured on an L4 (December 2026): first setup without a cache **≈ 17–18 min** (environment ≈ 1 min,
CUDA compiler ≈ 0.5 min, extension build ≈ 12 min, weights + model load ≈ 4 min); each generation
(texture 2048, ~120k triangles) **≈ 4 min**. A full session with one model cost ≈ 0.8 compute units.
With the [extension cache](#speed-up-prebuilt-extension-cache-optional) the compiler and build steps are
skipped and setup takes **≈ 6 min** (measured on L4).

---

## Prerequisites

1. **Python 3.11+ and [uv](https://docs.astral.sh/uv/)** — `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. **A paid Google Colab plan with GPU access** (e.g. Colab Pro / Pro+ / pay-as-you-go compute units or a Google AI plan that includes Colab compute) so that an **L4** runtime can be allocated.
3. **google-colab-cli, signed in once**
   ```bash
   uv tool install google-colab-cli
   colab sessions      # first run opens a browser to sign in; afterwards it should print "No active sessions"
   colab usage         # shows your compute-unit balance
   ```
   For headless machines you can use Application Default Credentials instead
   (`gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`)
   and set `TRELLIS2_COLAB_AUTH=adc`. If you have never used Colab with this account, open
   <https://colab.research.google.com/> once in a browser to accept the Terms of Service.
4. **A Hugging Face account and token** — create one at <https://huggingface.co/settings/tokens>.
   A *read* token is enough. Use a *write* token only if you enable `TRELLIS2_CACHE_AUTO_UPLOAD`.
   Either set `HF_TOKEN` in the MCP server env, or run `hf auth login` once (the cached token is used
   automatically when `HF_TOKEN` is not set).
5. **Approval for Meta DINOv3 (gated model)** — TRELLIS.2 conditions on
   [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
   Open that page **logged in with the same account as `HF_TOKEN`**, fill in and accept the license
   form, and wait for the approval e-mail (it is reviewed manually and can take a while).
   - Before renting a GPU, `trellis2_start_session` checks this for free and fails with
     `dinov3_not_approved` if access is missing — no compute units are spent.
   - On the VM, the same problem shows up as `GatedRepoError` / `403 ... Access to model ... is restricted`
     (`dinov3_access_denied`). Fix: accept the license, wait for approval, start a new session.

Check everything in one go (prints a JSON report, no GPU is rented):

```bash
uvx trellis2-colab-mcp --doctor      # uses HF_TOKEN or your `hf auth login` token
```

---

## Installation & MCP configuration

The server speaks MCP over **stdio** and works with any MCP client.

```bash
uvx trellis2-colab-mcp --help                 # from PyPI (once published)
uvx --from git+https://github.com/<owner>/trellis2-colab-mcp trellis2-colab-mcp --help   # from GitHub
# from a local clone:
uv run trellis2-colab-mcp --help
```

Generic `mcpServers` entry (adapt to your client's config format):

```json
{
  "mcpServers": {
    "trellis2": {
      "command": "uvx",
      "args": ["trellis2-colab-mcp"],
      "env": {
        "HF_TOKEN": "hf_your_read_token",
        "TRELLIS2_ALLOWED_DIR": "/path/to/your/3d-workspace",
        "TRELLIS2_COLAB_CLI": "/absolute/path/to/colab"
      }
    }
  }
}
```

MCP clients often start servers with a minimal `PATH`; if `colab` is not found, set
`TRELLIS2_COLAB_CLI` to the output of `which colab`. All tool paths must be **absolute**
(`~` is expanded).

### Environment variables

| Variable | Required | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `HF_TOKEN` | **yes**\* | – | Hugging Face token (read; write if auto-upload is on). Never logged, never put on a command line. \*If unset, the token cached by `hf auth login` (`$HF_HOME/token`, honours `HF_TOKEN_PATH`) is used |
| `TRELLIS2_CACHE_REPO` | no | – | Your HF repo for prebuilt CUDA extensions, e.g. `<your-hf-username>/trellis2-colab-cache` |
| `TRELLIS2_CACHE_AUTO_UPLOAD` | no | `false` | Upload the freshly built extensions to `TRELLIS2_CACHE_REPO` after a source build |
| `TRELLIS2_CACHE_REPO_TYPE` | no | `model` | `model` or `dataset` |
| `TRELLIS2_COLAB_CLI` | no | `colab` on `PATH` | Path of the `colab` executable |
| `TRELLIS2_COLAB_AUTH` | no | CLI default (`oauth2`) | `oauth2` or `adc` |
| `TRELLIS2_LOCAL_CACHE_DIR` | no | OS cache dir (e.g. `~/Library/Caches/trellis2-colab-mcp`, `~/.cache/trellis2-colab-mcp`) | ONNX model, `state.json`, logs |
| `TRELLIS2_ALLOWED_DIR` | no | – | If set, every input/output path must resolve inside this directory (symlink escapes are rejected) |
| `TRELLIS2_BIREFNET_MODEL` | no | `lite` | `lite` (224 MB, fast) or `general` (973 MB, highest quality) |
| `TRELLIS2_REPO_REF` | no | `main` | Branch/tag/commit of `microsoft/TRELLIS.2` to install |

---

## License hygiene (commercially clean pipeline)

- This project is **MIT licensed** (see [LICENSE](LICENSE)).
- Background removal uses **BiRefNet (MIT)** exported to ONNX
  ([`onnx-community/BiRefNet_lite-ONNX`](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) /
  [`onnx-community/BiRefNet-ONNX`](https://huggingface.co/onnx-community/BiRefNet-ONNX)), pinned to a commit
  and verified by SHA-256, running on `onnxruntime` locally — PyTorch is not a dependency.
- **`briaai/RMBG-2.0` is deliberately never used.** It is licensed CC BY-NC 4.0 (non-commercial) and
  TRELLIS.2's default `pipeline.json` references it. On the VM this server replaces TRELLIS.2's
  background-removal hook with a stub *before* the pipeline loads, so RMBG-2.0 is neither downloaded
  nor executed; images always arrive already cut out.
- TRELLIS.2 (code and `TRELLIS.2-4B` weights) is MIT licensed by Microsoft. DINOv3 is distributed by
  Meta under its own license that you accept on Hugging Face — review it for your use case. The
  CUDA extensions built on the VM (nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o-voxel, flash-attn)
  keep their own licenses; check them (notably NVIDIA's nvdiffrast license) before commercial use.

---

## Speed-up: prebuilt extension cache (optional)

A fresh Colab VM has to compile TRELLIS.2's CUDA extensions from source, which can take a long time
(tens of minutes). You can keep the compiled result in **your own** Hugging Face repo:

1. Create a write token and a (private) repo, e.g. `<your-hf-username>/trellis2-colab-cache`
   (it is also created automatically as private on the first upload).
2. Set `TRELLIS2_CACHE_REPO=<your-hf-username>/trellis2-colab-cache` and `TRELLIS2_CACHE_AUTO_UPLOAD=true`.
3. Start one session. After the source build succeeds, the wheels (`extensions.tgz`), a TRELLIS.2
   source snapshot (`trellis2_repo.tgz`) and a `manifest.json` are uploaded under
   `v2/py312-torch2.8.0-cu128-sm<arch>/<ref>/` (for example `v2/py312-torch2.8.0-cu128-sm89/main` on L4).
4. Later sessions on the same GPU architecture restore them: no CUDA compiler download and no
   compilation (`session_info.restored_from_cache: true`). The key depends only on the pinned runtime,
   the GPU architecture and the TRELLIS.2 ref, **not** on Colab's preinstalled torch/CUDA, so Colab
   image updates do not invalidate it. Measured on an L4 (December 2026): setup with the cache
   **≈ 6.3 min** instead of ≈ 17 min (restore ≈ 15 s, environment ≈ 1 min, weights ≈ 0.5 min, model
   load ≈ 4 min). The first upload adds ≈ 1.3 min (≈ 370 MB stored in your repo).

You can set `TRELLIS2_CACHE_AUTO_UPLOAD=false` afterwards and use a read token.

---

## Cost management & safety

Colab bills compute units (CU) while a VM is assigned, whether or not it is working. This server uses
several independent guards:

1. **Explicit teardown + verification.** `trellis2_stop_session` asks the VM to release itself
   (`google.colab.runtime.unassign()`), runs `colab stop`, then checks `colab sessions` and returns
   `verified_zero_sessions`. If session setup fails at any point, the VM is released automatically.
2. **On-VM watchdog (survives client crashes).** A detached process on the VM releases it when there has
   been no work for `idle_timeout_minutes` (default 20, range 5–60), or when a job/setup exceeds a hard
   time limit. It keeps working if your laptop sleeps, the network drops or the MCP client is killed.
3. **Local exit hooks + persisted state.** On normal exit, `SIGINT`, `SIGTERM` or `SIGHUP` the server
   releases the sessions it manages. Session metadata is stored in `state.json` (mode 0600), so after a
   crash a restarted server reports leftovers as `orphaned` in `trellis2_status` and can stop them; it
   refuses to rent a new VM while one is still running. While the server runs, a local idle reaper mirrors
   the watchdog.
4. **No double booking.** `trellis2_start_session` returns the existing session instead of renting a second VM.

Recommended practice: one session per task, queue all generations/retakes, then stop. If in doubt:

```bash
colab sessions        # list every active runtime on your account
colab stop --all      # stop them (or use trellis2_stop_session with stop_all=true)
colab usage           # compute-unit balance and current burn rate
```

> `stop_all=true` stops **every** Colab session on the account, including ones you started by hand.

---

## Security notes

- `HF_TOKEN` is never placed on a command line, in code sent to the VM, in Colab CLI history, in tool
  responses or in logs. It is written to a local 0600 temp file, sent with `colab upload` (the CLI
  history records only the paths), read and deleted on the VM and kept there only as
  `~/.cache/huggingface/token` (0600); the local temp copy is deleted immediately. Log output passes
  through a masking filter (`hf_***`).
- All subprocesses use argument lists with `shell=False`, never inherit the MCP stdio pipe, and run
  with secrets stripped from their environment.
- Paths are normalised with `Path.resolve()`; with `TRELLIS2_ALLOWED_DIR` set, anything outside
  (including via `..` or symlinks) is rejected. Existing `.glb` files are never overwritten unless
  `overwrite=true`; the original input image is never modified.
- State, logs, temp files and the model cache are created with 0600/0700 permissions.
- stdout carries JSON-RPC only: the real stdout file descriptor is reserved for the protocol, and
  `print()`, native library output and child processes are redirected to stderr / log files.

---

## Troubleshooting

| Symptom (`error.code`) | Fix |
| :--- | :--- |
| `colab_cli_not_found` | `uv tool install google-colab-cli`; set `TRELLIS2_COLAB_CLI` to an absolute path |
| `colab_auth_error` | Run `colab sessions` in a terminal to sign in again, or use ADC (`TRELLIS2_COLAB_AUTH=adc`) |
| `gpu_unavailable` / `colab_command_failed` on allocation | No quota/capacity for that GPU: check `colab usage`, retry later or use `gpu_type="A100"` |
| `dinov3_not_approved` / `dinov3_access_denied` | Accept the DINOv3 license on Hugging Face with the token's account and wait for approval |
| `session_lost` | The VM was released (watchdog, Colab limit or manual stop). Start a new session |
| `remote_state_lost` | The VM kernel restarted or crashed. Stop the session and start a new one |
| `inference_process_died` | The inference process crashed (often out of GPU memory); `error.message` shows its last error lines. Start a new session, try a smaller `texture_size` |
| `command_failed` during setup | A build step failed; `error.message` contains the compiler/linker error lines and `error.details.remote_log` the full VM log |
| `cuda_toolkit_unavailable` | The CUDA 12.8 compiler could not be installed (micromamba and apt both failed). Retry later or use the extension cache |
| `attention_unavailable` | Neither prebuilt flash-attn nor xformers passed a GPU attention test on this GPU. Report it with the remote log |
| `output_exists` | Choose a new `output_path` or pass `overwrite=true` |
| Setup is slow | Without a cache the first setup takes ≈ 17–18 min on L4 (mostly compiling); configure the [extension cache](#speed-up-prebuilt-extension-cache-optional) |

Setup phases shown in `trellis2_status`: `allocating_vm`, `uploading_worker`, `probing_gpu`,
`restoring_cache`, `creating_environment`, `installing_cuda_toolkit`, `building_extensions`,
`verifying_extensions`, `uploading_cache`, `starting_inference_process`, `downloading_weights`,
`loading_model`; generation: `queued_for_inference`, `inferring`, `exporting_glb`, `downloading`.

Full logs: `<cache dir>/logs/server.log` and `<cache dir>/logs/jobs/<job_id>.log` (`trellis2_status`
returns the exact `log_file`). When setup fails, the VM-side log is saved as
`<cache dir>/logs/jobs/<job_id>.remote.log` before the VM is released.

Notes on parameters: `target_faces` is passed to TRELLIS.2's GLB export as the mesh simplification
target, so the final triangle count is approximate. `texture_size` should be a power of two.
T4 (16 GB) is accepted but TRELLIS.2 is validated on ≥ 24 GB GPUs.

---

## Development

```bash
uv sync
uv run pytest                 # unit tests with a fake Colab backend (no network, no CU)
uv run trellis2-colab-mcp --doctor
```

The real end-to-end test **spends compute units** and is excluded by default:

```bash
TRELLIS2_E2E_IMAGE=/path/to/image.png HF_TOKEN=hf_xxx uv run pytest -m e2e -s
```

Layout: `server.py` (FastMCP tools, stdio guard, exit hooks) · `service.py` (session/job logic) ·
`jobs.py` (per-session FIFO worker) · `colab_cli.py` / `colab_backend.py` (CLI wrapper, VM protocol) ·
`birefnet.py` (local background removal) · `security.py` · `state.py` · `logs.py` ·
`remote/trellis2_mcp_worker.py` (uploaded to the VM: kernel-side controller, the venv `serve` inference
process and the idle watchdog).

---

## 日本語クイックガイド

**できること**: ローカル画像 → 背景透過 PNG（ローカル・無料）→ Colab GPU 上の TRELLIS.2-4B で `.glb` 生成 → 指定パスへ保存 → VM 破棄と 0 台確認。画像生成や Blender 後処理は対象外です。

1. **準備**
   - Python 3.11+ と `uv` をインストール
   - Colab 有料枠（L4 が使えるプラン）で `uv tool install google-colab-cli` → `colab sessions` を一度実行してブラウザでログイン
   - Hugging Face でトークン（read）を発行し、`HF_TOKEN` に設定するか `hf auth login` を一度実行（`HF_TOKEN` 未設定時はログイン済みトークンを自動使用）
   - **DINOv3 の利用承認**: <https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m> を `HF_TOKEN` と同じアカウントで開き、ライセンスに同意して承認メールを待つ（未承認だと `dinov3_not_approved` で、GPU を借りる前に止まります）
   - `HF_TOKEN=hf_xxx uvx trellis2-colab-mcp --doctor` で事前チェック
2. **MCP 設定**: 上記の `mcpServers` 例に `HF_TOKEN` を設定（必要なら `TRELLIS2_ALLOWED_DIR` で読み書き範囲を制限、`TRELLIS2_COLAB_CLI` に `which colab` の結果を指定）。
3. **使い方**: `trellis2_start_session` → `trellis2_status` で `ready` を待つ → `trellis2_generate`（seed 等を変えてリテイク可）→ **最後に必ず `trellis2_stop_session`**（`verified_zero_sessions: true` を確認）。
4. **高速化（任意）**: 自分の HF リポジトリを `TRELLIS2_CACHE_REPO` に設定し、初回だけ `TRELLIS2_CACHE_AUTO_UPLOAD=true`（write トークン）でビルド済み拡張を保存すると、次回以降はソースビルドを省略できます（L4 実測：セットアップ約 17 分 → 約 6 分）。
5. **所要時間の目安（L4・2026-12 実測）**: キャッシュなしの初回セットアップ約 17〜18 分、1 体の生成約 4 分。VM 上では Colab 既存の環境を使わず、固定した環境（Python 3.12 / torch 2.8 / CUDA 12.8）を作って動かすため、Colab の更新の影響を受けにくい作りです。
6. **課金の安全装置**: 明示停止＋0 台検証、VM 側の無操作ウォッチドッグ（既定 20 分で自動解放）、MCP サーバー終了時の自動停止と `state.json` による取り残し検知、の多重ガード。心配なときは `colab sessions` / `colab stop --all` / `colab usage` で手動確認できます。
7. **ライセンス**: 本体は MIT。背景除去は MIT の BiRefNet（ONNX）をローカル実行し、非商用ライセンス（CC BY-NC 4.0）の `briaai/RMBG-2.0` は Colab 側・ローカル側ともに一切ロードしません。
