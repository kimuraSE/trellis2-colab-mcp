# AGENTS.md

## プロジェクト概要
ローカル画像から `microsoft/TRELLIS.2-4B` で `.glb` を生成する MCP サーバー（Python 3.11+ / FastMCP / stdio）。
推論は Google Colab の GPU 上、背景除去はローカルの BiRefNet ONNX で行う。利用者向けの説明と環境変数は README.md を参照。
ユーザーへの応答は日本語で行う。

## セットアップ
- `uv sync`（依存の追加・更新も uv で行い、`uv.lock` を手で編集しない）

## 実行
- `uv run trellis2-colab-mcp --help`
- `uv run trellis2-colab-mcp --doctor`：colab CLI のログイン、HF トークン、DINOv3 の承認を確認する（GPU は借りない）
- 引数なしで起動すると stdio の MCP サーバーになる。動作確認は対話起動ではなくテストで行う

## テスト
- 全体：`uv run pytest`（e2e は除外済み。数秒で終わり、ネットワークは不要）
- 絞り込み：`uv run pytest tests/test_service.py -k <テスト名>`
- Colab は `tests/conftest.py` の `FakeBackend`、背景除去は `FakePredictor` で代替する。`Backend` に操作を足したら `FakeBackend` にも実装する
- テストで実際の HF トークンファイルを読まない（`HF_HOME` を tmp に向ける）
- `uv run pytest -m e2e` は実際の Colab を使い CU を消費する。下記の承認ルールに従う

## 実 Colab の扱い（課金）
- CU を消費する操作（`colab new`、`trellis2_start_session`、`uv run pytest -m e2e` など）は、ユーザーの明示的な承認なしに実行しない
- 読み取り専用の `colab sessions`・`colab usage` と `--doctor` は自由に実行してよい
- VM 側のコード（`remote/`）は、2026-12-12 に L4 で画像から GLB の生成まで実機検証済み。ローカルでは確かめきれないため、変更したら変更点とリスクを報告し、必要ならユーザーの承認を得て実機で確認する

## コード規約（ツールで強制されていないもの）
- stdout は JSON-RPC 専用。`print()` を使わず `logs.get_logger()` で出力する
- ツールの整数パラメータは `ge`/`le` だけで制約し、`Literal` や `enum` にしない（Gemini 系クライアントが 400 を返す）。出力モデルは入れ子にせず、`$ref` や `$defs` を生まない形にする（tests/test_schemas.py が検査）
- ツールの応答は 10 KiB 未満に収める。`server._call()`（中の `fit_response`）を通して返す
- 想定内の失敗は `Trellis2Error(code, message, next_action)` で送出し、`next_action` に利用者が次にすべきことを書く
- ユーザーが指定したパスは必ず `security.PathPolicy` を通す
- サブプロセスは引数リストと `shell=False` で実行する。colab CLI は必ず `ColabCli.run()` を経由する（stdin の隔離、秘密情報を除いた env、全体ロック）
- HF トークンは argv、VM に送るコード、ログ、ツール応答に出さない。VM へは `colab upload` だけで渡し、ログは `mask()` を通す
- 状態ファイル、ログ、一時ファイルは `security.py` のヘルパーで 0600/0700 で作る

## ディレクトリ構成の要点
- `src/trellis2_colab_mcp/server.py`：ツール定義、stdout ガード、終了時フック
- `service.py`：セッションとジョブの業務ロジック（課金漏れ防止の中心）
- `colab_cli.py`・`colab_backend.py`：colab CLI のラッパーと、VM とのプロトコル（`@@T2W@@` で始まる 1 行の JSON）
- `remote/trellis2_mcp_worker.py`：VM にそのままアップロードされ、2 か所で動く。1 つは Jupyter カーネル（Colab の Python 3.13）で、制御役とウォッチドッグを担う。もう 1 つは固定 venv（Python 3.12 / torch 2.8.0+cu128、定数 `PINNED_STACK`）の推論プロセス `serve`。両方の Python で動く構文で書き、top-level の import は標準ライブラリだけにする。torch などの重いモジュールは、名前が `_serve` / `serve` で始まる関数の中でだけ import する（どちらもテストで検査）
- VM ではインストール・ビルド・確認をすべて venv の Python で行い、Colab のシステム Python には何も入れない。venv は Colab の環境（`LIBRARY_PATH` などを除く）を引き継がないので、パッケージや検索パスの不足に注意する

## 固有のハマりどころ
- SIGTERM ハンドラは `os._exit` で終了する。`SystemExit` に戻すと、stdin を開いたまま終了を待つ一部の MCP クライアントの起動役とお互いに待ち合い、プロセスが終わらなくなる（tests/test_stdout.py が検査）
- MCP クライアントがこのディレクトリのソースを `uv --directory <repo> run` で直接起動している場合がある。変更は次に開いたセッションにそのまま反映されるので、テストが通らない状態で作業を終えない
- 背景除去に `briaai/RMBG-2.0`（CC BY-NC 4.0）を使わない。VM 側でも TRELLIS.2 の rembg をスタブに差し替えている。Google Drive のマウントも使わない

## セキュリティ・禁止事項
- 公開 OSS が前提。個人のユーザー名、ホームディレクトリの絶対パス、トークン、個人の HF リポジトリ名をコード・テスト・ドキュメントに書かない
- `.env`、トークン、生成物（`*.glb`、`*.png`、`*.onnx`、`*.tgz`）をコミットしない（`.gitignore` を参照）
- `~/.config/colab-cli/`（colab CLI の状態ファイル）を直接編集しない

## Git / PR
- コミット前に `uv run pytest` を通す
