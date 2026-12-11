## Context

動機は proposal.md の Why を参照。現状の実装で今回の失敗に関わる点は次のとおり（いずれもコードで確認済み）。

- VM 側ワーカーの `_build_extensions` は、各拡張を `pip wheel --no-build-isolation --no-deps`（`-v` なし）でビルドする。`Task.run` は失敗時に終了コードしか報告しないため、コンパイラの出力がどこにも残らない。
- 同じ関数は、まず `pip wheel flash-attn` を最大 3600 秒実行し、失敗してから xformers に切り替える。配布 wheel がない torch 2.14 / CUDA 13 では、ソースビルドに最大 1 時間を使ってしまう。
- `TORCH_CUDA_ARCH_LIST`（例 `8.9`）と `MAX_JOBS` はすでに設定済み。CuMesh の `setup.py` は arch を直接書いておらず、この変数に従う。同じ環境で nvdiffrast と nvdiffrec はビルドできている。
- セットアップに失敗すると、ローカル側の `_run_start` が finally で VM を解放する。VM 上の詳細ログ（`/content/trellis2_mcp/logs/<task>.log`）は、そのとき一緒に消える。ポーリングで届くのは 1 回あたり最大 150 行だけである。
- 進捗ポーリングの `colab exec` は 90 秒で打ち切る。依存パッケージのインストール中に 2 回超過したが、再試行で回復した。

外部の事実（2026-12 時点）

- flash-attn の最新配布版 v2.8.3.post2 の wheel は、CUDA 12 / torch 2.4〜2.8 / cp39〜cp313 だけで、CUDA 13 と torch 2.9 以降はない。
- xformers 0.0.36 は `torch>=2.10` を要求する純 Python の wheel で、コンパイルは不要。
- CuMesh の上流 issue #16 / #37 で、新しい CUB / libcu++ による `src/clean_up.cu` のコンパイルエラー（`int3_decomposer` の戻り値の型、`cub::DeviceRadixSort::SortPairs` のオーバーロード）が報告されている。

## Goals / Non-Goals

**Goals:**
- 失敗したとき、`trellis2_status` だけで原因（コンパイラのエラー行）が分かるようにする
- アテンションの準備でソースビルドを一切しないようにする
- CuMesh などのサードパーティ拡張に、CUDA 13 向けの最小限の修正を自動で当てられる仕組みを用意する
- 実機検証の手順と、B 案へ切り替える条件を明確にする

**Non-Goals:**
- VM 上に固定バージョンの Python / torch / CUDA 環境を作ること（B 案。別 change で扱う）
- CuMesh などのフォークを公開・保守すること
- ローカル側の MCP ツールの引数と戻り値の形を変えること
- GPU の空きがないときの自動フォールバック（A100 の 503 など）。今回の範囲外

## Decisions

### D1. ビルドを詳細ログ付きで実行し、エラー行を抜き出してメッセージに載せる
- 拡張とアテンションの `pip wheel` に `-v` を付ける。`Task.run` は、コマンド開始時のログのバイト位置を覚えておく。失敗したら、そのコマンドの出力範囲からエラー行を抜き出し、`TaskFailed` のメッセージに「拡張名 + 最大 5 行」を載せる。全体は 1000 文字以内で、`scrub()` を通す。
- エラー行の判定は純粋関数（例 `extract_error_lines(text)`）にして、ローカルで単体テストする。
  - 拾うもの：`error:`、`fatal error`、`nvcc fatal`、`undefined reference`、`Killed`（メモリ不足を示唆）など
  - 除くもの：`subprocess-exited-with-error`、`ERROR: Failed building wheel`、`Failed to build` など、pip が出す定型文
- 詳細ログの全文を残すため、ローカル側はセットアップ失敗時に VM を解放する**前に**、VM 上のタスクログを `colab download` で `<logs>/jobs/<job_id>.remote.log` に保存する（ベストエフォート）。保存したパスはエラーの `details` に入れる。
- 検討した代替案
  - `python setup.py bdist_wheel` を直接実行する案：非推奨の経路で、pip のビルド手順と挙動が変わるため不採用。
  - 環境変数 `PIP_VERBOSE` を使う案：効果は同じだが、引数で明示したほうが読みやすいため不採用。

### D2. 拡張ソースの互換パッチ表
- 取得（clone）した直後に、パッチ表を順に当てる。各パッチは「対象ファイル・検出パターン・置換内容」の組で、純粋関数で適用する。
- 検出パターンがない場合は何もせずにログへ記録し、すでに適用済みなら二度目は当てない（冪等）。
- 最初の候補は CuMesh の `src/clean_up.cu`（上流 #37 と同じ方針：戻り値の型を `::cuda::std::tuple` にそろえ、`<cuda/std/tuple>` を include し、`SortPairs` の呼び出し形を修正する）。正確な内容は、検証ラン 1 で実際のエラーを見てから決める。
- 検討した代替案
  - 自前フォークに固定する案：公開 OSS として保守負担と供給網リスクが増えるため不採用。
  - 古い CuMesh のコミットに固定する案：CUDA 13 の問題は解決しないため不採用。
  - 上流への PR：並行して出すのはよいが、この change の完了条件にはしない。

### D3. アテンションは「配布 wheel の取得だけを試し、だめなら xformers」
- `FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE` を付けて `pip wheel flash-attn` を実行する（時間制限 10 分）。
  - 配布 wheel があれば、コンパイル済みのものが取得される。
  - なければ、CUDA 拡張を含まない wheel ができるだけで、ソースビルドは起きない。
- インストール後、別プロセスで `import flash_attn_2_cuda` を確かめる。失敗した場合は flash-attn をアンインストールし、`pip wheel --no-deps xformers` に切り替えて `import xformers.ops` を確かめる。
- 選んだ実装は、これまでどおり manifest とセッション情報（`attn_backend`）に記録する。
- 検討した代替案
  - 対応表（torch・CUDA・Python の組み合わせ）を固定で持つ案：flash-attn が新しい版を配布したときに古くなるため、主な判定には使わない。
  - flash-attn のソースビルドを許す案：1 時間前後かかり、課金も増えるため不採用。

### D4. ポーリングの時間制限を 90 秒から 180 秒にする
- 失敗とみなすまでの連続回数（6 回）は変えない。高負荷時の一時的な超過を吸収するのが目的で、実際の待ち時間が増えるのは遅延が起きたときだけ。
- 検討した代替案：遅延の原因を調べる案。費用対効果が低いため今回は見送る。
- 追加（検証ラン 2 の初回を受けて）：新しい VM で最初に行う `begin_setup` の `colab exec` は、Jupyter カーネルの起動待ちを含むため、時間制限を 120 秒から 300 秒にする。さらに、時間切れなどの一時的な失敗では 1 回だけ再試行する。`begin_setup` は同じタスク ID なら冪等（2 回目は「開始済み」を返す）なので、重複実行は起きない。

### D5. 実機検証の手順と B 案への切り替え
1. **検証ラン 1**（L4、約 10 分、約 0.4 CU）：D1・D3・D4 を入れた状態でセットアップを実行し、CuMesh のコンパイルエラーを確定させる。もしそのまま通った場合は、ラン 2 の内容まで続けて進める。
2. D2 のパッチを作り、ローカルで単体テストする。
3. **検証ラン 2**（L4、約 30〜40 分、約 1.2〜1.5 CU）：全拡張のビルドから、xformers による 1 体の生成と GLB のダウンロードまでを通し、最後に `trellis2_stop_session` で 0 台を確認する。
- 各ランは、実行の直前にユーザーの承認を得る。
- 次のいずれかに当たれば A 案を中止し、B 案の change を起こす。
  - CuMesh のエラーが 2 回のパッチ修正で解消しない
  - FlexGEMM、o-voxel、cubvh でも CUDA 13 のエラーが続き、パッチの対象が 3 ファイルを超える
  - xformers で TRELLIS.2 の推論が失敗する
  - torch 2.14 上で TRELLIS.2 本体が動かない

## Risks / Trade-offs

- [`-v` でログが大きくなり、ポーリングでの転送が追いつかない] → エラー行はメッセージで届け、全文は失敗時にダウンロードする（D1）。ポーリングは今までどおり 150 行に間引く。
- [`FLASH_ATTENTION_SKIP_CUDA_BUILD` の挙動が想定と違い、ソースビルドが始まる] → 時間制限 10 分で打ち切って xformers へ切り替える。検証ラン 1 で、ログから実際の挙動を確かめる。
- [xformers 0.0.36 が TRELLIS.2 の疎アテンション（varlen / BlockDiagonalMask）に対応していない] → 検証ラン 2 で確かめる。失敗したら B 案の条件に当たる。
- [サードパーティのソースにパッチを当てることで、上流が更新されたときに当たらなくなる] → 検出パターンがなければ適用しないので、ビルド自体は試みる。パッチの適否はログに残る。
- [検証中に Colab のランタイムがまた変わる] → キャッシュキーとログの環境情報で検知できる。検証結果には、そのときの環境を記録する。
- [検証で CU を消費する] → 合計約 2 CU。各ランは事前に承認を得る。

## Migration Plan

- データとキャッシュの形式は変えない。既存のキャッシュエントリは torch のバージョンがキーに入っているため、今回の環境とは衝突しない。
- 戻すときは、ワーカーと `colab_backend.py` の変更を元に戻すだけでよい。

## Open Questions

- （解決済み）CuMesh などに当てるパッチの正確な内容。検証ラン 1 で確定した（下記「検証ラン 1 の結果」）。

## 検証ラン 1 の結果（2026-12-11）

- 環境：Colab L4、Python 3.13、torch 2.14.1+cu130、CUDA 13.0。約 6 分、0.11 CU。停止後に稼働 0 台を確認した
- D1 が機能し、`trellis2_status` に実際のエラーが表示された：`#error C++20 or later compatible compiler is required to use PyTorch`
- 原因は CUB / libcu++ ではなく C++ の規格だった。torch 2.14 は `-std=c++20` を付けるが、CuMesh・FlexGEMM・o-voxel の `setup.py` が後ろに `-std=c++17` を付け、後ろの指定が優先されるため、すべてのソースが torch のヘッダで止まる
- D2 のパッチ表を拡張した。各パッチに任意の適用条件（`when`）を持たせ、torch のヘッダが C++20 を必須にしている環境（`torch_requires_cxx20`、VM 上で `torch/all.h` から判定）でだけ、3 つの `setup.py` の `"-std=c++17"` を `"-std=c++20"` に置き換える
- C++20 で通した後に、CUB 関連のエラー（上流 #16 / #37）が出る可能性は残る。検証ラン 2 で確かめ、出た場合はパッチ修正の 2 回目として扱う

## 検証ラン 2 の結果（2026-12-11）

- 初回：新しい VM の最初の `colab exec` が 120 秒で時間切れ（`colab new` も約 46 秒かかり、Colab 側が遅延していた）。ビルド前に止まり、VM は自動解放された。D4 に 300 秒への延長と 1 回の再試行を追加した
- 再実行：セットアップは成功した（キャッシュなしで 16.7 分、`attn_backend: xformers`、C++20 パッチで 3 つの拡張がビルドできた）。消費は 0.69 CU
- 生成は `AttributeError: 'DINOv3ViTModel' object has no attribute 'layer'` で失敗した。transformers 5.x で DINOv3ViTModel の構造が変わった（`rope_embeddings` → `rotary_emb`、`layer` → `model`）。TRELLIS.2 は 4.57 系の構造を参照している
- 対応：transformers を `>=4.56,<5` に固定する（純 Python のパッケージなので、Colab の torch / CUDA には手を入れない）。TRELLIS.2 側を 5.x 向けに書き換える案は、層の呼び出し規約まで変わっている可能性があるため採らない。transformers 4.57 は `huggingface_hub<1.0` を要求するので、依存パッケージのインストールをキャッシュ復元より前に移し、カーネルに読み込まれた huggingface_hub の新旧が混ざらないようにする

## 検証ラン 3 の結果と判断（2026-12-11）

- セットアップは成功（20.5 分）。transformers の固定で DINOv3 の特徴抽出は通過し、推論が始まった。消費は 0.76 CU（この change の合計 1.56 CU）
- アテンション計算で失敗した：`xformers.ops.memory_efficient_attention ... unavailable because mslk could not be imported`。xformers 0.0.36 は計算カーネルを別パッケージ mslk に任せている。mslk は PyTorch の版ごとに配布される（1.0.0〜1.4.0 が torch 2.10〜2.13 と 2.15 に対応）が、Colab の torch 2.14 向けの版は存在しない
- D3 の確認の不備：`import xformers.ops` だけでは、カーネルが使えないことを検出できない（エラーは演算を参照した時点で出る）。xformers を使う場合は、実際の演算で確認する必要がある
- 判断：D5 の切り替え条件「xformers で TRELLIS.2 の推論が失敗する」に該当。ユーザーの判断で A 案を打ち切り、B 案（固定環境）へ移る。この change の成果（診断ログ、パッチの仕組み、C++20 パッチ、transformers の固定、`begin_setup` の再試行、ポーリングの延長）は B 案でもそのまま使う

