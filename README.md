# LittleWhite_rl_mjlab

小白四足機器人的強化學習訓練，建立在 [mjlab](https://github.com/mujocolab/mjlab)
（MuJoCo-Warp）上。

| 機型 | Task | 內容 |
|---|---|---|
| `little_white_v3_pro` | `Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-CTS-MoE` | 走路、斜坡、樓梯。老師／學生同時訓練（CTS），學生用 4 個專家的 MoE 網路，只靠自身感測器 |
| `little_white_v4` | `Mjlab-Velocity-Flat-Little-White-V4` 等 4 個 | 平地走路，見 [docs/v4_tasks.md](docs/v4_tasks.md) |

`list-envs` 會列出全部 task。

V3 Pro 的 task 改寫自 [bigreddog_rl_mjlab](https://github.com/morrisx28/bigreddog_rl_mjlab) 的
BigRedDog Plus 版。演算法、地形和獎勵項目相同，機器人、馬達、延遲和隨機化換成
V3 Pro 實機量到的值，這些值只用在 V3 Pro，沒有套到 V4。每一項改動和原因在 [docs/differences.md](docs/differences.md)。

## 安裝

需要 Linux、NVIDIA 顯示卡和 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync --extra cu128 --group dev
```

每次打開新的終端機，先啟用環境，下面的指令才找得到：

```bash
source .venv/bin/activate
```

不要用 `uv run`：它會把 PyTorch 換成另一個版本，訓練中尤其危險。訓練引擎會從 bigreddog_rl_mjlab 的固定版本下載，不用另外裝 mjlab。

## 訓練 V3 Pro

先確認模擬器真的用了設定的值，再開始：

```bash
python scripts/check_env.py
```

```bash
scripts/train.sh start
```

訓練跑在 tmux 裡，關掉終端機或筆電不會中斷。

| 要做的事 | 指令 |
|---|---|
| 看進度和剩餘時間 | `scripts/train.sh status` |
| 看即時畫面 | `tmux attach -t littlewhite_v3pro`，按 `Ctrl-b` 再按 `d` 離開 |
| 看曲線 | `tensorboard --logdir logs/rsl_rl --port 6006` |
| 暫停 | `scripts/train.sh pause` |
| 從最新的 checkpoint 續跑 | `scripts/train.sh resume` |

- 預設 4096 隻、20000 次迭代，每 250 次存一個 checkpoint。顯示卡記憶體不夠時減少數量：
  `NUM_ENVS=2048 scripts/train.sh start`。
- 顯示卡上有別的程式時，`start` 和 `resume` 會停下來並列出是誰在用。
- 續跑會開一個新的紀錄資料夾，步數、懲罰進度、地形難度和速度範圍都會接上。

結果在 `logs/rsl_rl/little_white_v3_pro_robogauge/<日期>_moe_cts/`。

## 看訓練結果

```bash
play Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-CTS-MoE --checkpoint-file <model_XXXX.pt>
```

遠端沒有螢幕時加 `--viewer viser`，再用瀏覽器打開它印出的網址。

步頻、抬腳高度、傾斜和跌倒次數可以用這個量，跑在 CPU 上，訓練中也能用：

```bash
python scripts/measure_gait.py <model_XXXX.pt> --terrain stairs_up --level 5
```

照參考設定練出來的步態偏小碎步，原因和試過的改法在
[docs/differences.md](docs/differences.md) 最後一節。

## 匯出給機器人

```bash
python scripts/export_onnx.py <model_XXXX.pt>
```

- 輸入 225 個值：角速度 ×0.25、重力方向、指令、關節角度、關節速度 ×0.05、上一個動作，
  **每一項各自放 5 步（舊到新）**，再接下一項。輸出 12 個動作。
- 關節目標 = 站姿（0／0.9／-1.8）+ 0.25 × 動作，kp 25、kd 0.5，50 Hz。
- 關節順序 FL、FR、RL、RR，每條腿是髖、大腿、小腿。腳本會檢查順序，不對就不產生檔案。

**上機前**先用[實機參數紀錄](docs/v3_pro_real_params.md)第 6 節的方法測試，門檻是
全部不跌倒、最大傾斜 12 度以下。這個 repo 還沒有任何一個 policy 上過實機。

## 檔案

| 位置 | 內容 |
|---|---|
| `src/littlewhite_rl/robots/little_white_v3_pro/` | 模型、馬達設定、實機量到的數字（`real_params.py`） |
| `src/littlewhite_rl/tasks/robogauge_v3_pro/` | 環境、獎勵、課程、學習設定 |
| `src/littlewhite_rl/robots/little_white_v4/` | V4 模型和馬達設定 |
| `src/littlewhite_rl/tasks/velocity_v4/` | V4 的 4 個平地 task |
| `scripts/` | V3 Pro 的檢查環境、訓練、量步態、匯出 |
| `tests/` | `pytest` |
| `legacy/mjlab-1.6.0/` | V4 的原始程式和分階段訓練腳本，要用 mjlab 1.6.0，不能直接在這裡跑 |

## 來源和授權

Apache-2.0，見 [LICENSE](LICENSE)。改寫自 mjlab 和 bigreddog_rl_mjlab（Apache-2.0）；
V3 Pro 模型來自 csl_mujoco（BSD-3-Clause），V4 模型來自 UIE47061/little_white_v4。完整說明在 [NOTICE](NOTICE)。
