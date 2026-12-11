## 1. 小検証：コンパイラの取得方法を決める（design D3 / D7-1）

- [x] 1.1 見込み（CPU ランタイム・約 10 分・CU はごく少量）を示してユーザーの承認を得る。承認後、CPU ランタイムで次を実測する：uv による Python 3.12 の venv 作成と torch 2.8.0+cu128 のインストール時間、CUDA 12.8 の取得（候補 a：apt `cuda-toolkit-12-8`、候補 b：micromamba の conda-forge 一式）、`TORCH_CUDA_ARCH_LIST=8.9` での小さな torch CUDA 拡張のコンパイル。結果（使える候補、所要時間、`CUDA_HOME`）を design.md に記録し、終了後に稼働 0 台を確認する

## 2. 固定構成と venv（design D1 / D2）

- [x] 2.1 ワーカーに `PINNED_STACK`（Python 3.12、torch 2.8.0、torchvision 0.23.0、cu128 インデックス、CUDA 12.8、flash-attn 2.8.3、transformers `>=4.56,<5`）を追加し、manifest に記録する。単体テストで定数と manifest の内容を確認する
- [x] 2.2 uv の取得（`pip install --target <BASE>/tools uv`）、venv の作成（`uv venv --python 3.12 --seed`）、torch と依存パッケージのインストール（`uv pip install --python <venv>/bin/python ...`）を、コマンドを組み立てる純粋関数として実装する。単体テストで、コマンドがすべて venv か `<BASE>/tools` を対象にしていて、システムの site-packages を変えないことを確認する
- [x] 2.3 `_pip`・`_wheel_command`・`_module_loads`・`_verify_imports`・`_prepare_attention` が、対象のインタプリタを引数で受け取るように変える。既存のテストを venv のパスで通るように更新し、`uv run pytest tests/test_remote_worker.py` が通ることを確認する

## 3. CUDA 12.8 のコンパイラ（design D3）

- [x] 3.1 タスク 1.1 の結果に基づいて、コンパイラの取得（小検証の結果により b（micromamba）→ a（apt）の順）を実装する。キャッシュがないときだけ実行し、`CUDA_HOME` と `TORCH_CUDA_ARCH_LIST`（GPU の compute capability から）をビルド環境に設定する。単体テストで、キャッシュがあるときは実行されないこと、b が失敗したら a に進むこと、ビルド環境の変数を確認する

## 4. 環境の判定とキャッシュ（design D5）

- [x] 4.1 キャッシュキーを `PINNED_STACK` と `nvidia-smi` の compute capability と ref から作る（スキーマ v2）。`nvidia-smi` の出力の解析と、キーの生成を純粋関数にし、Colab にあらかじめ入っている torch の版がキーに影響しないことを単体テストで確認する
- [x] 4.2 セッション情報（GPU 名、VRAM、torch / CUDA / Python の版、`torch_requires_cxx20`）を、venv の Python で別プロセスとして調べるように変える。カーネルのコードで torch を import しないことを、静的チェックの単体テストで確認する

## 5. 推論プロセス（design D4）

- [x] 5.1 ワーカーに実行モード `serve` を追加する。内容は、状態ファイル（`starting` → `downloading_weights` → `loading_model` → `ready` / `failed`）、重みのダウンロード（カーネルから移す）、rembg をスタブに差し替えたパイプラインの読み込み、キューを古い順に処理すること、ジョブごとの状態ファイルとログの追記。パイプラインを偽物に差し替えた単体テストで、状態の遷移と、ジョブの成功・失敗の書き出しを確認する
- [x] 5.2 カーネル側のセットアップを変更する。venv の Python で `serve` を起動し、状態ファイルを phase に反映しながら `ready` を待つ。pid を 1 秒ごとに確かめ、異常終了したら推論プロセスのログのエラー行つきで失敗させる。途中で落ちる偽の推論プロセスを使った単体テストで、1 分以内に失敗が報告されることを確認する
- [x] 5.3 カーネル側の生成タスクを、`jobs/<id>.queued` の作成と状態ファイルの反映に置き換える。ハートビートの busy / idle と pid の監視も行う。偽の推論プロセスを使った単体テストで、成功・失敗・途中終了（`inference_process_died`）の 3 通りを確認する
- [x] 5.4 カーネル内でパイプラインを持つ経路（`_STATE["pipeline"]`）を取り除く。`ping` / `ready` を「推論プロセスが生きていて、状態が ready」に変える。`entry` の各操作の単体テストが通ることを確認する

## 6. アテンションの演算確認（design D6）

- [x] 6.1 アテンションの採用判定を、venv の Python で GPU 上の小さな演算を実行する方式に変える（flash-attn：`flash_attn_varlen_func`、xformers：`memory_efficient_attention` と `BlockDiagonalMask`）。単体テストで、演算用のコード片の内容と、演算が失敗した実装を採用しないこと（読み込みだけ成功する xformers を含む）を確認する

## 7. ローカル側の調整

- [x] 7.1 セットアップの時間制限（`SETUP_MAX_SECONDS` など）が、キャッシュなしの所要時間（コンパイラの準備を含めて約 30 分）に十分か確かめ、必要なら調整する。新しい phase 名（`creating_environment`、`installing_cuda_toolkit`、`starting_inference_process` など）がそのまま `trellis2_status` に表示されることを確認する。`uv run pytest` が全件通ることを確認する

## 8. 実機検証（design D7）

- [x] 8.1 ワーカーがカーネル（Python 3.13）と venv（Python 3.12）の両方で構文エラーにならないことを確認する（`uv run --no-project --python 3.13 python -m py_compile …` と、`--python 3.12` で同じ確認）
- [x] 8.2 フル検証：見込み（L4・約 25〜30 分・約 0.8〜1.0 CU）を示してユーザーの承認を得る。承認後、キャッシュなしでセットアップから 1 体の生成までを実行する。出力が `glTF` で始まる GLB であること、`session_info` に固定構成の版と `attn_backend` が出ることを確認し、最後に稼働 0 台を確認する。失敗した場合は、エラー行と VM ログをもとに原因と次の手をユーザーに報告して判断を仰ぐ
- [ ] 8.3 （2026-12-12 ユーザー判断により今回は未実施。README に設定手順あり）キャッシュ検証（任意）：ユーザーが `TRELLIS2_CACHE_REPO` と書き込み権限のあるトークンを設定した場合だけ、承認を得て 2 回のセッションを実行する。1 回目でアップロードし、2 回目で `restored_from_cache: true` になって、コンパイルなしで ready になることと所要時間を確認する

## 9. ドキュメントと後片付け

- [x] 9.1 README に、構成（固定環境と推論プロセス）、セットアップの所要時間（キャッシュあり / なし）、トラブルシュート（新しい phase、`<job_id>.remote.log`、`inference_process_died`）を追記する。AGENTS.md の VM 側の記述（検証状況と構成）を更新し、内容を読み直して確認する
- [x] 9.2 `colab-cuda13-compat` の未完了タスク（5.4・6.1）がこの change で置き換わったことを、その change の tasks.md に書き添え、アーカイブするかどうかをユーザーに確認する
