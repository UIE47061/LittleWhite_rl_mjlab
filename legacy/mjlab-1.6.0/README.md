# 小白 V3、V4 的舊訓練程式

從 `little_room:~/U1_ws/mjlab` 原封不動複製過來的，只有程式和模型，沒有訓練紀錄。
原本的資料夾還在，沒有動過。

這些檔案是給 **mjlab 1.6.0**（官方版 commit `8bb2bc9`）用的，和這個 repo 主要使用的
1.5.3 分支版不相容，所以不會自動載入。要用的話：

```bash
git clone https://github.com/mujocolab/mjlab.git && cd mjlab && git checkout 8bb2bc9
```

再把這裡的 `src`、`scripts`、`tests` 蓋進去。
