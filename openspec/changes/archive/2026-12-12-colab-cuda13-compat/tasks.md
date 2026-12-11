## 1. ビルド失敗の診断性（design D1）

- [x] 1.1 VM ワーカーに、ビルド出力からエラー行を抜き出す純粋関数を追加する。拾うもの：`error:`、`fatal error`、`nvcc fatal`、`undefined reference`、`Killed`。除くもの：pip の定型文。最大 5 行・全体 1000 文字で `scrub()` を通す。`tests/test_remote_worker.py` に、定型文の除外・行数上限・トークンのマスク・メモリ不足（Killed）の判定のテストを追加し、`uv run pytest tests/test_remote_worker.py` が通ることを確認する
- [x] 1.2 `Task.run` を変更する。コマンド開始時のログ位置を記録し、失敗時はその範囲から 1.1 でエラー行を抜き出して、拡張名と一緒に `TaskFailed` のメッセージへ載せる。拡張と flash-attn / xformers の `pip wheel` には `-v` を付ける。エラーを出して終了するダミーコマンドを `Task.run` で実行する単体テスト（ログの保存先は tmp に向ける）で、メッセージにエラー行が入ることを確認する
- [x] 1.3 ローカル側を変更する。セットアップ失敗で VM を解放する前に、VM 上のタスクログを `<logs>/jobs/<job_id>.remote.log` にダウンロードし（ベストエフォート）、そのパスをエラーの `details` に入れる。`Backend` プロトコルと `FakeBackend` に操作を追加する。`tests/test_service.py` で、失敗時にファイルが保存されてパスが返ること、ダウンロードが失敗しても解放処理が止まらないことを確認する

## 2. アテンション実装の選択（design D3）

- [x] 2.1 VM ワーカーのアテンション準備を変更する。`FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE` を付けた `pip wheel flash-attn`（時間制限 10 分）でビルド済み wheel の取得だけを試み、別プロセスで `import flash_attn_2_cuda` を確かめる。失敗したら flash-attn を外して xformers の wheel に切り替え、`import xformers.ops` を確かめる。両方だめなら、理由と次の行動を含む `TaskFailed` にする。判定ロジックを純粋関数に分け、3 通り（flash_attn / xformers / 両方失敗）の単体テストが通ることを確認する
- [x] 2.2 選んだ実装が manifest の `attn_backend`、`_verify_imports` の確認対象、セッション情報の `attn_backend` で一致していることを確かめる。キャッシュから復元する経路でも同じ実装が選ばれることを、単体テストまたはコードレビューで確認する

## 3. 拡張ソースの互換パッチの仕組み（design D2）

- [x] 3.1 「対象ファイル・検出パターン・置換内容」からなるパッチ表と、それを当てる純粋関数を VM ワーカーに追加する。適用済みかどうかの目印を付けて冪等にし、パターンがなければ当てずにログへ記録する。単体テストで、1 回目は適用される・2 回目は何も変わらない・パターンがなければ変更されない、の 3 点を確認する
- [x] 3.2 拡張の clone 直後にパッチ表を適用するよう `_build_extensions` を変更する（表は空のままでもビルド手順が変わらない）。`uv run pytest` が全件通ることを確認する

- [x] 3.3 transformers を `>=4.56,<5` に固定する。TRELLIS.2 の DINOv3 特徴抽出が 4.x の内部属性（`rope_embeddings`・`layer`）を参照しており、5.x では `rotary_emb`・`model` に変わって生成が失敗したため（検証ラン 2）。あわせて依存パッケージのインストールをキャッシュ復元より前に移し、カーネル内で huggingface_hub の新旧が混ざらないようにする。単体テストで固定の指定を確認し、`uv run pytest` が全件通ることを確認する

## 4. ポーリングの時間制限（design D4）

- [x] 4.1 `colab_backend.py` の進捗ポーリング（`poll`）の時間制限を 90 秒から 180 秒にする。`uv run pytest` が全件通ることを確認する

- [x] 4.2 新しい VM でセットアップを開始させる最初の `colab exec`（`begin_setup`）の時間制限を 120 秒から 300 秒にし、時間切れなどの一時的な失敗では 1 回だけ再試行する（`begin_setup` は同じタスク ID なら冪等）。検証ラン 2 の初回でカーネル起動待ちが 120 秒を超えたことへの対応。単体テストで、1 回目の時間切れ後に成功する・2 回とも失敗したらエラーになる・時間切れ以外のエラーは再試行しない、の 3 点を確認する

## 5. 実機検証と A / B の判断（design D5）

- [x] 5.1 `uv run pytest` の全件成功と、VM ワーカーが Colab と同じ Python で構文エラーにならないことを確認する（`uv run --no-project --python 3.13 python -m py_compile src/trellis2_colab_mcp/remote/trellis2_mcp_worker.py`）
- [x] 5.2 検証ラン 1：見込みの CU（L4・約 0.4 CU）を示してユーザーの承認を得る。承認後、MCP 経由で L4 のセッションを起動し、CuMesh の実際のエラー（`trellis2_status` のエラーと `<job_id>.remote.log`）を記録する。終了後は `trellis2_stop_session` で `verified_zero_sessions: true` を確認する
- [x] 5.3 ラン 1 のエラーに基づいて CuMesh（必要なら cubvh など）のパッチをパッチ表に追加する。実際の元コード片に当てる単体テストが通ることを確認する。パッチ修正が 2 回目に入っても解消の見込みがなければ 5.5 へ進む
- [ ] 5.4 （change `colab-pinned-runtime` で置き換え済み：2026-12-12 に固定環境で生成まで成功）（B 案への切り替えにより未完了：セットアップは成功したが、生成は mslk の欠如で失敗。design.md「検証ラン 3 の結果と判断」参照）検証ラン 2：見込みの CU（L4・約 1.2〜1.5 CU）を示してユーザーの承認を得る。承認後、全拡張のビルドから xformers による 1 体の生成（ユーザーが指定するテスト画像を使う）までを実行し、出力が `glTF` で始まる GLB であることと、`session_info.attn_backend` を確認する。最後に `trellis2_stop_session` で 0 台を確認する
- [x] 5.5 B 案へ切り替える条件（design D5）に照らして判断し、結果（環境、アテンション実装、所要時間、消費 CU）をユーザーに報告する。条件に当たった場合は、残りの作業を止めて B 案の change を提案する

## 6. ドキュメント

- [ ] 6.1 （change `colab-pinned-runtime` で置き換え済み：2026-12-12 に固定環境で生成まで成功）（A 案が成立しなかったため未実施）検証で A 案が成立した場合に、README のトラブルシュートに CUDA 13 環境での挙動（アテンション実装の自動選択、`<job_id>.remote.log`）を追記する。AGENTS.md の「VM 側のコードは実機で未検証」の記述を検証結果に合わせて更新し、内容を読み直して確認する
