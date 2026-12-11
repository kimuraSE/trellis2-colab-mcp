## Why

Colab の GPU ランタイム（2026-12 時点で Python 3.13 / torch 2.14.1+cu130 / CUDA 13.0）上で `trellis2_start_session` を実行すると、CUDA 拡張 CuMesh のビルドが「No available output」のまま exit 1 で失敗する。そのため 3D 生成を一度も実行できていない。原因の候補は CUDA 13 の CUB / libcu++ と CuMesh `src/clean_up.cu` の非互換（上流 CuMesh#16 / #37 に類似報告あり）だが、ワーカーがコンパイラの出力を捨てているため確定できない。加えて、torch 2.14 / CUDA 13 向けの flash-attn 配布 wheel は存在しない（v2.8.3.post2 は torch 2.4〜2.8 / CUDA 12 のみ）。このため CuMesh を通しても、flash-attn のソースビルド（最大 1 時間）で止まる。

方針は「Colab のランタイムに追従して直す（A 案）」を先に試すこと。実機検証で詰まったら、固定環境を VM 上に作る B 案（別 change）に切り替える。B 案は毎回の起動が 1〜2 分長くなるため、A で解決できるならそれを優先する。

## What Changes

- VM 側の拡張ビルドを詳細ログ付きで実行し、失敗時はコンパイラのエラー行をジョブのエラーメッセージに含める（`trellis2_status` で原因が見えるようにする）
- 拡張ソースの取得後に、CUDA 13 向けの互換パッチを自動適用する（対象パターンがある場合だけ、冪等に適用）。パッチの内容は、実機で得た実際のエラーに基づいて決める
- アテンションのバックエンドを、ソースビルドを行わずに選ぶ。flash-attn の配布 wheel が使えればそれを使い、使えなければ xformers（コンパイル不要の配布版）に即座に切り替える
- VM への進捗ポーリングの時間制限を見直し、依存パッケージのインストール中に起きた一時的な制限超過を減らす
- 実機での 2 段階検証（CuMesh のエラー確定 → 1 体生成）と、B 案へ切り替える判断基準を定める

## Capabilities

### New Capabilities
- `colab-session-setup`: Colab VM 上での TRELLIS.2 実行環境のセットアップ（拡張のビルド、ランタイム互換性、アテンションの選択、失敗時の診断情報）

### Modified Capabilities
（なし。既存の spec はない）

## Impact

- `src/trellis2_colab_mcp/remote/trellis2_mcp_worker.py`：ビルド手順、エラー抽出、互換パッチ、アテンション選択
- `src/trellis2_colab_mcp/colab_backend.py`：ポーリングの時間制限
- `tests/test_remote_worker.py` ほか：上記の純粋関数（エラー抽出、パッチ適用、バックエンド選択）の単体テスト
- 実機検証で Colab の CU を約 2 消費する見込み（L4、2 回）。各回の実行前にユーザーの承認を得る
- ビルド済み拡張キャッシュの manifest に、選ばれたアテンションのバックエンドを記録する（キャッシュの形式自体は変えない）
- 公開 API（5 つの MCP ツールの引数と戻り値の形）は変更しない
