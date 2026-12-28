# 小白 V4 的原始程式

從 `little_room:~/U1_ws/mjlab` 原封不動複製過來的，只有程式和模型，沒有訓練紀錄。
原本的資料夾還在，沒有動過。

這些檔案是給 **mjlab 1.6.0**（官方版 commit `8bb2bc9`）用的，和這個 repo 主要使用的
1.5.3 分支版不相容，所以不會自動載入。要用的話：

```bash
git clone https://github.com/mujocolab/mjlab.git && cd mjlab && git checkout 8bb2bc9
```

再把這裡的 `src`、`scripts` 蓋進去。

- 4 個平地 task 已經搬到 `src/littlewhite_rl/tasks/velocity_v4/`，可以直接用。
- 分階段訓練的腳本會讀原本 `logs/` 裡的權重，那些權重不在這個 repo。
- 舊的 V3 沒有放進來。`scripts/v4_ppo_g1/run.sh` 打包原始碼時會用到 V3 的 task 資料夾，
  要跑那個腳本得從原本的資料夾補上。
