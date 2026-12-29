# Little White V4 的走路 task

4 個平地 task，原本是在 mjlab 1.6.0 寫的：

| Task | 內容 |
|---|---|
| `Mjlab-Velocity-Flat-LittleWhite-V4` | 只有靜站和 0.35～0.55 m/s 前進 |
| `Mjlab-Velocity-Go2-Flat-LittleWhite-V4` | 前後、左右、轉向，參考 Go2 平地設定，馬達上限 10 Nm |
| `Mjlab-Velocity-Go2-Motor-Flat-LittleWhite-V4` | 同上，馬達改用 Go2 的剛性和扭力上限 |
| `Mjlab-Velocity-Go2-Tracking-Flat-LittleWhite-V4` | 同上，再加重追蹤速度的獎勵 |

原本的名稱是 `...-Little-White-V4`，這裡統一寫成 `LittleWhite`。

```bash
train Mjlab-Velocity-Flat-LittleWhite-V4 --env.scene.num-envs 256
```

V4 的馬達、摩擦和延遲**沒有**實機數字。V3 Pro 量到的值不適用，也沒有套過來。

## 和 mjlab 1.6.0 的原版比對（2026-12-29）

- 兩個版本各展開一次設定，每個 task 約 1000 項，只差兩版各自多出來、沒有用到的欄位。
- 關掉隨機化、用相同動作跑 60 步（1.2 秒）：關節和機身位置、每一項獎勵都相同。
- 用原本練好的模型走：要求 0.4／0.5／0.6 m/s，走出 0.39／0.49／0.57，16 隻 8 秒沒有跌倒。
- 沒有測：在這裡重新訓練、在顯示卡上跑 V4。

原版借用 mjlab 的 Go1 平地設定。這裡沒有放 Go1，需要的部分寫在
`src/mjlab/tasks/velocity/config/little_white_v4/base_cfg.py`。
