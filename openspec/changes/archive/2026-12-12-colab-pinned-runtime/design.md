## Context

動機は proposal.md の Why を、検証の経緯は `colab-cuda13-compat/design.md`（検証ラン 1〜3 の結果）を参照。現状の実装で B 案に関わる点は次のとおり（コードで確認済み）。

- VM 側ワーカーは、インストール・ビルド・インポート確認をすべて `sys.executable`（カーネルのシステム Python 3.13 と、Colab の torch 2.14）で行う（`_pip`、`_wheel_command`、`_module_loads`、`_verify_imports`）
- `_probe_env` はカーネル内で torch を import して GPU を調べる。モデルはカーネル内の `_STATE["pipeline"]` に常駐し、生成はカーネルのスレッドで実行される
- ローカル側は、`entry` の操作（`begin_setup` / `begin_generate` / `poll` / `shutdown`）、タスクログ（`/content/trellis2_mcp/logs/<task>.log`）、ハートビートを通じてだけ VM とやりとりする
- A 案で入れた仕組み（`-v` ビルドとエラー行の抽出、VM ログの保存、互換パッチ表と `when` 条件、transformers の固定、`begin_setup` の再試行、ポーリング 180 秒）は、実行するインタプリタに依存しない

外部の事実（2026-12 時点で確認済み）

- flash-attn 2.8.3.post2 の配布 wheel は CUDA 12 / torch 2.4〜2.8 / cp39〜cp313 に対応し、`cu12torch2.8 … cp312` が存在する
- Colab のドライバは CUDA 13 に対応しており、CUDA 12.8 向けにビルドしたバイナリも実行できる（ドライバの後方互換性）

## Goals / Non-Goals

**Goals:**
- Colab にあらかじめ入っている版から独立した、固定構成の環境で、セットアップから生成までを通す
- キャッシュのキーを固定構成から作り、キャッシュがあればコンパイラの準備とビルドを省く
- カーネルは制御役に徹し、torch を読み込まない（カーネルの GPU メモリ使用をなくす）
- ローカルとのプロトコルとツールの戻り値の形を変えない

**Non-Goals:**
- 固定構成の版を利用者が環境変数で変えられるようにすること（定数として 1 か所にまとめるだけ）
- Colab の環境で直接動かす A 案の経路を残すこと（コードからは外す）
- モデル重みのキャッシュ（毎回 Hugging Face からダウンロードする）
- 複数の推論プロセスでの並列生成

## Decisions

### D1. 固定構成
- 構成は次のとおりで、ワーカー内の定数 `PINNED_STACK` 1 か所にまとめ、manifest にも記録する。
  - Python 3.12
  - torch 2.8.0 / torchvision 0.23.0（PyTorch の cu128 インデックス）
  - ビルド用コンパイラ：CUDA 12.8
  - flash-attn 2.8.3（配布済み wheel）
  - transformers `>=4.56,<5`
- 選んだ理由
  - flash-attn の配布 wheel がある最新の torch で、mslk が要らない
  - cu128 は T4（sm75）から Blackwell（sm120）まで対応する
  - TRELLIS.2 の公式手順（torch 2.6 / cu124）とも近い
- 検討した代替案
  - torch 2.6 + cu124：公式の初期値だが、Blackwell 世代に対応しないため不採用。
  - torch 2.10 以降：flash-attn の配布 wheel がなく、xformers が mslk を要求するため不採用。

### D2. venv は uv で作り、Colab のシステム環境には手を入れない
- uv は、カーネルの pip で `pip install --target <BASE>/tools uv` として作業ディレクトリに入れる。システムの site-packages は変更しない。
- `uv venv --python 3.12 --seed <BASE>/venv` で venv を作る。uv が管理する Python を取得し、`--seed` で pip も入れる。
- torch は `uv pip install --python <venv>/bin/python torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128` で入れる。
- 依存パッケージ（A 案の `BASIC_PACKAGES`）も、同じく venv に入れる。
- 既存の `_pip` / `_wheel_command` / `_module_loads` / `_verify_imports` は、インタプリタを引数（venv の Python）で受け取るように変える。ビルド手順はそのまま使える。
- 検討した代替案
  - システム Python 3.13 の上で torch だけを入れ替える案：Colab のパッケージを壊し、カーネルと版が衝突するため不採用。
  - conda で環境ごと作る案：作成に時間がかかり、uv で足りるため不採用。

### D3. CUDA 12.8 のコンパイラは、キャッシュがないときだけ用意する
- 候補 a：NVIDIA の apt リポジトリから `cuda-toolkit-12-8` を入れる（`/usr/local/cuda-12.8`）。
- 候補 b：micromamba で conda-forge の CUDA 12.8 一式（`cuda-nvcc`、`cuda-cudart-dev`、`cuda-cccl`、`libcublas-dev`、`libcusparse-dev` など）を `<BASE>/cuda12` に入れる。
- 実装は a を試し、失敗したら b に切り替える。どちらが Colab で使えるかは、先に小さな検証（タスク 1）で確かめ、結果を本書に記録する。
- ビルド時は、選んだ場所を `CUDA_HOME` に設定する。`TORCH_CUDA_ARCH_LIST` は GPU の compute capability から決める。
- 検討した代替案：pip の `nvidia-*-cu12` パッケージを組み合わせて `CUDA_HOME` を作る案。ヘッダとライブラリが複数パッケージに分かれていて組み立てが壊れやすいため、第 3 候補にとどめる。

### D4. 推論は venv の常駐プロセスで行い、ファイルで受け渡す
- 推論プロセスは、同じワーカーファイルの新しい実行モード `serve` を venv の Python で起動したもの（`start_new_session`）。モデル重みのダウンロードとパイプラインの読み込みを行い、状態を `<BASE>/inference/status.json` に原子的に書く。状態は `starting` → `downloading_weights` → `loading_model` → `ready`、または `failed`。
- 生成の受け渡し
  - カーネル側の生成タスクは、ローカルからアップロードされたリクエストに対して `jobs/<id>.queued` を作る。
  - 推論プロセスは、それを古い順に 1 件ずつ処理する。結果は `jobs/<id>_status.json` に書き、ログはそのジョブのタスクログに追記する。ポーリングで届くログは今までどおり。
- カーネル側の生成タスクは、状態ファイルを見て phase と結果をそのまま反映する。あわせて推論プロセスの pid を 1 秒ごとに確かめ、消えていれば推論プロセスのログの末尾からエラー行を抜き出して、`inference_process_died` で失敗させる。
- ハートビート（busy / idle）とウォッチドッグは、今までどおりカーネル側が受け持つ。
- `ping` と `ready` は、「推論プロセスが生きていて、状態が `ready`」を意味する。
- 検討した代替案
  - カーネルに venv の site-packages を足して import する案：Python 3.13 と 3.12、torch 2.14 と 2.8 が衝突するため不可。
  - 推論プロセスにローカル HTTP サーバーを持たせる案：ポートとスレッドの管理が増えるうえ、ファイル受け渡しのほうがクラッシュ後の状態を追いやすいため不採用。
  - ジョブごとにプロセスを起動する案：毎回モデルの読み込みで 2〜3 分かかり、常駐の意味がないため不採用。

### D5. 環境の判定とキャッシュキー
- キャッシュの復元は venv を作る前に行うので、キーは `PINNED_STACK` の定数と、`nvidia-smi` で得た compute capability、TRELLIS.2 の ref から作る。
  - 例：`v2/py312-torch2.8.0-cu128-sm89/main`
  - 中身が venv 用の wheel に変わるので、スキーマを v2 に上げる。
- GPU 名や VRAM などのセッション情報は、venv の Python で別プロセスとして調べ、JSON で受け取る。カーネルでは torch を import しない。
- C++20 パッチの条件判定（`torch_requires_cxx20`）は、venv の torch のヘッダで行う。torch 2.8 では偽になり、パッチは当たらない。
- キャッシュの復元とアップロードには、Colab にあらかじめ入っている huggingface_hub をカーネルから使う。カーネルでは pip を実行しないので、版が混ざる問題は起きない。

### D6. アテンション実装は GPU 上の演算で確かめる
- `_module_loads` の代わりに、venv の Python で小さな演算を実行する。
  - flash-attn：`flash_attn_varlen_func`
  - xformers：`memory_efficient_attention` と `BlockDiagonalMask`（TRELLIS.2 の疎アテンションと同じ経路）
- 演算が成功した実装だけを採用する。採用の順序（flash-attn の配布 wheel → xformers）とソースビルドをしない方針は、A 案の D3 のまま。

### D7. 実機検証
1. **小検証**（CPU ランタイム、約 10 分、CU はごく少量）：uv で venv と torch 2.8 を作る時間を測る。D3 の候補 a / b で CUDA 12.8 を用意し、小さな CUDA 拡張（`TORCH_CUDA_ARCH_LIST=8.9`）をコンパイルできるかを確かめる。
2. **フル検証**（L4、約 25〜30 分、約 0.8〜1.0 CU）：キャッシュなしでのセットアップから、1 体の生成と GLB のダウンロードまで。最後に `trellis2_stop_session` で 0 台を確認する。
3. **キャッシュ検証（任意）**：ユーザーが `TRELLIS2_CACHE_REPO` と書き込み権限を設定した場合だけ行う。1 回目でアップロードし、2 回目で復元して、ビルドなしで ready になることと時間を確かめる。
- 各回とも、実行の直前にユーザーの承認を得る。

## Risks / Trade-offs

- [CUDA 12.8 のコンパイラが Colab で入らない、または遅い] → 候補 a → b の順に試す。小検証で先に確かめる。必要なのはキャッシュがないときだけ。
- [uv が Python 3.12 を取得できない（ネットワークや配布元の障害）] → エラー行と次の行動を報告して失敗させる（VM は自動で解放）。代替の取得元は今回は用意しない。
- [毎回 torch（数 GB）を venv に入れるため、起動が 1〜2 分長くなる] → 合意済みのトレードオフ。uv の並列ダウンロードで短縮する。
- [torch 2.8 / cu128 が将来の Colab ドライバで動かなくなる] → ドライバは後方互換なので可能性は低い。起きた場合はエラー行で検出でき、`PINNED_STACK` の更新で対応する。
- [T4（sm75）など flash-attn 2 が非対応の GPU] → D6 の演算確認で xformers に切り替える（torch 2.8 用の xformers にはコンパイル済みカーネルが含まれる）。どれも使えなければ理由つきで失敗させる。
- [推論プロセスとカーネルの状態がずれる（片方だけが落ちる）] → カーネル側で pid と状態ファイルを両方見る。カーネルが落ちた場合はウォッチドッグが VM を解放する。
- [ディスク使用量：venv 約 6 GB、重み約 16 GB、コンパイラ約 4 GB] → Colab のディスク（100 GB 前後）に収まる。

## Migration Plan

- キャッシュのスキーマを v1 から v2 に上げる。v1 のエントリ（Colab の環境向け）は使われなくなる。
- ローカルとのプロトコル、MCP ツール、状態ファイルの形式は変えないので、ローカル側の移行作業はない。新しい phase 名はそのまま表示される。
- 戻すときは、ワーカーの変更を元に戻す（A 案の状態に戻る）。

## 小検証（タスク 1.1）の結果（2026-12-11）

- 環境：Colab の CPU ランタイム（Ubuntu 24.04、GCC 13.3、2 vCPU、12 GB）。8.5 分、終了後に稼働 0 台を確認
- uv の取得 3.8 秒、venv 作成 0.5 秒（Ubuntu 24.04 の Python 3.12.3 を使用）、torch 2.8.0+cu128 のインストール 79 秒
- 候補 a（apt）：NVIDIA の apt リポジトリは設定されておらず、keyring の追加が必要だった。最小構成のパッケージで約 3 分（update 4.7 秒 + keyring 3.7 秒 + インストール 167 秒）、4.5 GB。小さな CUDA 拡張（CUDAContext.h + CUB）のビルドと読み込みに成功
- 候補 b（micromamba / conda-forge）：取得 2.5 秒 + 環境作成 56 秒、3.3 GB。同じ拡張のビルドと読み込みに成功（`CUDA_HOME=<prefix>`、`CPATH` / `LIBRARY_PATH` に `targets/x86_64-linux` を指定）
- 決定：D3 の順序を入れ替え、**b を第一候補、a を予備**にする。b のほうが約 3 倍速く、作業ディレクトリの中で完結する（システムの apt ソースや `/usr/local` を変えない）ため、Colab のシステムに手を入れない方針にも合う

## フル検証（タスク 8.2）の結果（2026-12-12）

- 1 回目（0.5 分、ほぼ 0 CU）：`run_and_read` が実行コマンドのログ行まで返し、`nvidia-smi` の出力の解析に失敗して `no_gpu` と誤判定した。修正し、実際の Task の経路を通す回帰テストを追加した。あわせて、`uv venv --seed` が Python 3.12 では pip しか入れないこと（setuptools / wheel なし）を確認し、ビルド用のパッケージを依存に追加した
- 2 回目（6.7 分、0.16 CU）：nvdiffrec のリンクで `ld: cannot find -lcuda`。Colab が設定している `LIBRARY_PATH`（スタブの場所）をこちらが上書きしていたうえ、ドライバのスタブ（`cuda-driver-dev`）を入れていなかった。検索パスを上書きせず先頭に追加する形に改め、スタブを追加し、リンカーのエラー行も抽出するようにした
- 3 回目（21.6 分、0.81 CU）：**成功**
  - セットアップ 17.5 分（キャッシュなし）：venv と依存 約 0.7 分、CUDA 12.8（micromamba）約 0.4 分、拡張のビルド 約 12 分、重みの取得とモデルの読み込み 約 4 分
  - `session_info`：Python 3.12 / torch 2.8.0+cu128 / CUDA 12.8 / `attn_backend: flash_attn`（配布 wheel、演算確認済み）、キャッシュキー `v2/py312-torch2.8.0-cu128-sm89/main`
  - 生成 約 4 分（seed 42、texture 2048、target 120,000）：GLB 5.9 MB、頂点 104,062、三角形 118,723。trimesh で読み込み、PBR マテリアル（baseColor / metallicRoughness とも 2048²）を確認
  - 終了後、`verified_zero_sessions: true`
- このとき Colab にあらかじめ入っていたのは Python 3.13 / torch 2.14.1+cu130 / CUDA 13.0 で、それとは独立に動作したことを確認できた

## Open Questions

（なし。D3 のコンパイラ取得方法は、定めた候補を小検証で選ぶ手順になっており、方針とタスクの分け方は変わらない）
