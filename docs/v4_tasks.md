# Little White V4 的 task

從 `~/U1_ws/mjlab`（mjlab 1.6.0）搬過來的 4 個平地 task，名稱沒有改：

| Task | 內容 |
|---|---|
| `Mjlab-Velocity-Flat-Little-White-V4` | 只有靜站和 0.35～0.55 m/s 前進 |
| `Mjlab-Velocity-Go2-Flat-Little-White-V4` | 前後、左右、轉向，參考 Go2 平地設定，馬達上限 10 Nm |
| `Mjlab-Velocity-Go2-Motor-Flat-Little-White-V4` | 同上，馬達改用 Go2 的剛性和扭力上限 |
| `Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4` | 同上，再加重追蹤速度的獎勵 |

```bash
train Mjlab-Velocity-Flat-Little-White-V4 --env.scene.num-envs 256
```

訓練前先看顯示卡有沒有人在用。`scripts/` 裡的腳本是給 V3 Pro 的，不適用 V4。

## 搬過來改了什麼

- 模型、站姿、馬達設定和獎勵都沒有改，只改了 import 的位置。
- 原本借用 mjlab 的 Go1 平地設定，但這個 repo 用的分支版沒有 Go1，所以把需要的部分
  寫在 `src/littlewhite_rl/tasks/velocity_v4/base_cfg.py`。
- V4 的馬達、摩擦和延遲**沒有**實機數字。V3 Pro 量到的值不適用，也沒有套過來。

## 和原版比對的結果（2026-12-29）

- 兩個版本各展開一次設定，每個 task 約 1000 項，只差兩版各自多出來、沒有用到的欄位。
- 關掉隨機化、用相同動作跑 60 步（1.2 秒）：關節和機身位置、每一項獎勵都相同。
- 用原本練好的 `model_999.pt` 走：要求 0.4／0.5／0.6 m/s，走出 0.39／0.49／0.57，
  16 隻 8 秒沒有跌倒。
- 沒有測：在這裡重新訓練、在顯示卡上跑 V4。

## 沒有搬過來的

站高控制、分階段訓練（C2A～D2）、蒸餾和 `v4_*` 資料夾裡的腳本，原封不動放在
`legacy/mjlab-1.6.0/`。它們綁定 mjlab 1.6.0 和原本資料夾裡的權重，要在那邊跑。
