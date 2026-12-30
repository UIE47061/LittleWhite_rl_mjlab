# LittleWhite_rl_mjlab

小白四足機器人的強化學習訓練，建立在 [mjlab](https://github.com/mujocolab/mjlab)
（MuJoCo-Warp）上。框架已經包在 `src/mjlab/` 裡，不用另外安裝。

| 機型 | Task | 內容 |
|---|---|---|
| V3 Pro | `Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-CTS-MoE` | 走路、斜坡、樓梯。CTS（老師／學生同時訓練），學生是 4 個專家的 MoE 網路 |
| V3 Pro | `Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-Steep-CTS-MoE` | 從上面那個接著練 45 度斜坡和 20 公分樓梯，**只限模擬**，見 [docs/steep.md](docs/steep.md) |
| V3 Pro | `Mjlab-Recovery-LittleWhite-V3-Pro` | 跌倒後站起來，**只限模擬** |
| V4 | `Mjlab-Recovery-LittleWhite-V4` | 跌倒後站起來 |
| V4 | `Mjlab-Velocity-Flat-LittleWhite-V4` 等 4 個 | 平地走路，見 [docs/v4_tasks.md](docs/v4_tasks.md) |

`list-envs` 會列出全部 task。

- **CTS-MoE** 改寫自 [bigreddog_rl_mjlab](https://github.com/morrisx28/bigreddog_rl_mjlab)。
  機器人、馬達、延遲和隨機化換成 V3 Pro 實機量到的值，每一項改動和原因在
  [docs/differences.md](docs/differences.md)。
- **Recovery** 的做法、結果和限制在 [docs/recovery.md](docs/recovery.md)。
- V3 Pro 實機量到的值只用在 V3 Pro 的走路 task，沒有套到 V4。

## 安裝

需要 Linux、NVIDIA 顯示卡和 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/UIE47061/LittleWhite_rl_mjlab.git
```

```bash
cd LittleWhite_rl_mjlab
```

```bash
uv sync --extra cu128 --group dev
```

每次打開新的終端機，先啟用環境，下面的指令才找得到：

```bash
source .venv/bin/activate
```

不要用 `uv run`：它會把 PyTorch 換成另一個版本，訓練中尤其危險。

## 訓練

任何一個 task 都可以這樣開始：

```bash
train Mjlab-Recovery-LittleWhite-V4
```

結果在 `logs/rsl_rl/<實驗名稱>/<日期>/`，曲線用 `tensorboard --logdir logs/rsl_rl` 看。
顯示卡記憶體不夠時加 `--env.scene.num-envs 2048` 減少數量。

### V3 Pro 走路（CTS-MoE）

這個要跑比較久，用腳本放在 tmux 裡，關掉終端機或筆電不會中斷。先確認模擬器真的用了
設定的值，再開始：

```bash
python scripts/check_env.py
```

```bash
scripts/train.sh start
```

| 要做的事 | 指令 |
|---|---|
| 看進度和剩餘時間 | `scripts/train.sh status` |
| 看即時畫面 | `tmux attach -t littlewhite_v3pro`，按 `Ctrl-b` 再按 `d` 離開 |
| 暫停 | `scripts/train.sh pause` |
| 從最新的 checkpoint 續跑 | `scripts/train.sh resume` |

- 預設 4096 隻、20000 次迭代，每 250 次存一個 checkpoint。
- 顯示卡上有別的程式時，`start` 和 `resume` 會停下來並列出是誰在用。
- 續跑會開一個新的紀錄資料夾，步數、懲罰進度、地形難度和速度範圍都會接上。
- 接著練陡坡和高樓梯：`STEEP=1 ITERATIONS=30000 scripts/train.sh from <model_XXXX.pt>`。

## 看訓練結果

```bash
play Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-CTS-MoE --checkpoint-file <model_XXXX.pt>
```

遠端沒有螢幕時加 `--viewer viser`，再用瀏覽器打開它印出的網址。

下面都能在訓練中用。沒寫「只用 CPU」的要加 `--device cpu`：

| 量什麼 | 指令 |
|---|---|
| 走路的步頻、抬腳高度、傾斜、跌倒次數 | `python scripts/measure_gait.py <model_XXXX.pt> --terrain stairs_up --level 5` |
| 上得去幾度的斜坡、多高的樓梯（只用 CPU） | `python scripts/measure_climb.py <model_XXXX.pt> face_up 45` |
| 從每種跌倒姿勢站起來的成功次數 | `python scripts/evaluate_recovery.py Mjlab-Recovery-LittleWhite-V4 <model_XXXX.pt>` |

## 匯出走路 policy 給 V3 Pro

```bash
python scripts/export_onnx.py <model_XXXX.pt>
```

- 輸入 225 個值：角速度 ×0.25、重力方向、指令、關節角度、關節速度 ×0.05、上一個動作，
  **每一項各自放 5 步（舊到新）**，再接下一項。輸出 12 個動作。
- 關節目標 = 站姿（0／0.9／-1.8）+ 0.25 × 動作，kp 25、kd 0.5，50 Hz。
- 關節順序 FL、FR、RL、RR，每條腿是髖、大腿、小腿。腳本會檢查順序，不對就不產生檔案。

**上機前**先照[實機參數紀錄](docs/v3_pro_real_params.md)第 6 節測試，門檻是全部不跌倒、
最大傾斜 12 度以下。這個 repo 還沒有任何一個 policy 上過實機。

## 架構

```
src/mjlab/
  asset_zoo/robots/          機器人模型和馬達：little_white_v3_pro、little_white_v4
  tasks/velocity/config/     走路 task：每個機型一個資料夾
  tasks/recovery/            站起來 task：共用的環境和獎勵，config/ 裡是每個機型的數字
  rl/cts/                    CTS：老師／學生同時訓練
  rl/robogauge/              學生用的 MoE 網路
  terrains/robogauge.py      七種地形 × 十級難度
  terrains/steep.py          陡坡和高樓梯
  其他                       mjlab 1.5.3 框架
scripts/                     檢查環境、訓練、測試、匯出
docs/                        參數、差異和結果
tests/                       pytest
```

加新的機型或 task：在對應的 `config/` 底下新增一個資料夾，在它的 `__init__.py` 呼叫
`register_mjlab_task`，`list-envs` 就會看到。

## 來源和授權

Apache-2.0，見 [LICENSE](LICENSE)。框架是 mjlab 1.5.3；CTS、MoE 和 RoboGauge 的部分來自
bigreddog_rl_mjlab；V3 Pro 模型來自 csl_mujoco（BSD-3-Clause）；V4 模型來自
UIE47061/little_white_v4。完整說明在 [NOTICE](NOTICE)。
