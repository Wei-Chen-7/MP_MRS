# 怎样读懂全部代码

这份笔记是给你自己看的，所以用中文写。目标：以后教授指着任何一行问“这是干什么的”，你都能答。
大约九个晚上，每个晚上两小时左右。每晚的做法一样：先做练习，再读代码，最后合上电脑，把“能说出来”那一格
讲给自己听。讲不出来的地方就问 Claude。

想先听讲解也行：五个练习的答案和推导都在 `solutions.md` 里。看完合上它，再自己做一遍，才算是你的。

| 晚上 | 先做 | 再读 | 能说出来 |
|---|---|---|---|
| 1 | `ideas.md` 第 1 到 4 节 | `samples.py`、`mrs_read.py`、`download_data.py` | 数据从哪里来，真值写在哪里 |
| 2 | 练习 1：自己写 $s(t)$ | `mrs_model.py` 的 `prepare()` 和 `signal()` | 22 个参数各是什么 |
| 3 | （接着上一晚） | `mrs_model.py` 的 `residuals()` 和 `fit()`，`fig_e3.py` | 基线怎么去掉，为什么要九个起点 |
| 4 | 练习 2：推导 Fisher 矩阵 | `covariance()`、`ratio()`、`noise_from_misfit()` | 误差棒从哪里来， $R$ 的误差棒怎么算 |
| 5 | 练习 3：覆盖率 | `coverage.py`、`check_simulated.py` | 为什么抽整个实验，不抽单条谱 |
| 6 | `ideas.md` 第 7 节 | `fit_nuts.py`、`check_nuts.py`、`check_worst.py` | $\hat R$ 和“发散”各说明什么 |
| 7 | 练习 4：增益 | `gains.py`、`repair.py`、`check_after.py` | 增益从哪里学，为什么可以拟合完再加 |
| 8 | 练习 5：要几个实验 | `conformal.py`、`check_repair.py` | 重量怎么分，那一份“无穷大”是谁的 |
| 9 | `ideas.md` 第 10 节，`questions.md` 全部 | `score_all.py`、`rivals.py`、`fig_repair.py`、`stress.py`、`PREREG.md` | 主图上的每个数怎么来的，闭着眼猜能得几分 |

读一个文件的顺序：先读最上面的说明，再读最下面的 `if __name__ == "__main__":`，它告诉你每一步做什么，最后才读
中间的函数。

小窍门：改一个数，看结果怎么变，比读三遍有用。比如把 `mrs_model.py` 里的 `KNOTS` 改大一倍，再跑
`python fig_e3.py`。改之前先猜。玩完用 `git checkout mrs_model.py figures/` 恢复原样。
