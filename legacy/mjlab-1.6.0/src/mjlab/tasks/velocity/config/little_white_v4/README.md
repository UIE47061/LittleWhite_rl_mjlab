# Little White V4 平地任務

使用現有 mjlab，任務 ID 為 `Mjlab-Velocity-Flat-Little-White-V4`。模型取自 `UIE47061/little_white_v4` 的 `24f8b189644f91c302c04284dda937a803799e06`。V3 設定獨立保留。

| 腿 | Hip (rad) | Thigh (rad) | Calf (rad) |
|---|---:|---:|---:|
| FR、RR | +0.10 | +0.85 | −1.55 |
| FL、RL | −0.10 | +0.85 | −1.55 |

使用 mjlab 的平地速度任務和 RSL-RL PPO，總結方式遵循內建任務。Actor 使用單幀本體觀測、指令、前次動作及 0.6 秒小跑相位。初版只有 0.35–0.55 m/s 前進與 10% 靜站指令。採 50 Hz 控制、每軸 ±10 N·m、Go2 Flat 類的腳部接觸相位、足滑、抬腳與落腳獎勵，並保留 mjlab 基礎速度及姿態獎勵。

從 mjlab 根目錄執行。

```sh
bash scripts/train_little_white_v4_native_flat.sh
```

正式訓練使用種子 11、256 個環境和 1,000 次 PPO 更新。權重和任務參數在 `logs/rsl_rl/little_white_v4_flat/`。佇列狀態在 `logs/little_white_v4_flat/queue.log`。獨立驗收以種子 20121 測試 32 次靜站及各 32 次 0.40、0.50、0.60 m/s 前進，逐組記錄速度、對角小跑和環境重置次數。

```sh
.venv/bin/python -B scripts/tools/evaluate_little_white_v4_flat.py path/to/model_999.pt
```

2026-12-12 種子 11 完成 1,000 次 PPO 更新，靜站與 0.40、0.50、0.60 m/s 各 32/32，無重置。權重為 `logs/rsl_rl/little_white_v4_flat/2026-12-12_20-45-40_native_flat_seed11_204537/model_999.pt`，逐組資料為同目錄的 `model_999_flat_eval.json`。

## Go2 Flat 完整任務對照

新任務 ID 為 `Mjlab-Velocity-Go2-Flat-Little-White-V4`。舊任務與權重沿用原本的直行設定。

- 以 Go2 Flat 為參考，0–5,000 次更新的 vx 為 −0.5 到 +1.0 m/s、vy 為 ±0.5 m/s、偏航為 ±1.0 rad/s。120,000 控制步後擴為 vx −1 到 +2 m/s、vy ±1 m/s。指令每 3–8 秒更新，5% 靜站，啟用航向控制，並保留小指令死區。
- 對照 Go2 的 actor、critic 觀測順序、噪聲、編碼器偏差、足底摩擦、質心擾動、推擠、追蹤與落腳等獎勵。平地足高由足端相對地面高度計算。非足端接地達 10 N 或機身過度傾斜時終止。
- V4 保留原模型、內收站姿、每軸 ±10 N·m 和已驗證的 2 ms 物理步長。控制週期與 Go2 相同，皆為 20 ms。動作尺度採 Go2 的 0.25 rad，依 V4 致動範圍截幅。資料留在本機 TensorBoard。
- 使用 256 個環境、種子 11、24 步 rollout，共 10,001 次更新。每 100 次存檔。第 1,000 和 5,000 號 checkpoint、最終第 10,000 號 checkpoint 自動用種子 20121 驗收。每種速度或方向 32 回合，驗收包含前進、後退、左右側走、雙向轉向及混合指令。

```sh
bash scripts/train_little_white_v4_go2_flat.sh
```

執行狀態見 `logs/little_white_v4_go2_flat/queue.log`。權重和驗收 JSON 保存於 `logs/rsl_rl/little_white_v4_go2_flat/`。

[Go2 平地設定](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/config/go2/env_cfgs.py) · [速度任務設定](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/velocity_env_cfg.py) · [PPO 設定](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/config/go2/rl_cfg.py)

