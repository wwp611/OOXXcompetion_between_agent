<p align="center">
  <a href="docs/match.mp4"><img src="docs/match.gif" width="100%" alt="井字棋对战回放。蓝色 O 先占中心，绿色 X 落在右下，双方走满九步后和棋。"></a>
</p>

<h1 align="center">OOXX · 两个智能体的井字棋对决</h1>

<p align="center">从随机探索到贪心落子，两个智能体通过 30,000 局自我对弈学习棋局价值。</p>

<p align="center">
  <a href="docs/match.mp4"><b>▶ 高清回放 · 10 秒</b></a>　 · 　<a href="animation.py">对战动画源码</a>　 · 　<a href="OOXX.py">训练曲线源码</a>
</p>

## 第五步，为什么必须下在底边？

![对局的第 3、5、9 步，浅蓝色标出最新一手](docs/key-moves.svg)

**第 3 步**，蓝方 O 占住中心和右上角。绿方 X 在第 4 步抢下左下角，既挡住斜线，又和右下角的 X 连成威胁。**第 5 步**，O 只能补在底边中央，否则 X 下一步就能获胜。第 9 步，双方和棋。

## 训练了 30,000 局，谁赢得更多？

![每五千局为一组，蓝色为 O 获胜，绿色为 X 获胜，浅色为平局。柱内数字为平局率。](docs/training.svg)

每根柱代表 5,000 局，数字为平局率。第 20,000 局结束后，双方关闭随机探索。接下来的 5,000 局中有 **4,958 局**平局，最后 5,000 局全部打平。

这次训练中，双方在固定先手和相同的选点规则下反复走出了平局。要判断它们能否应对其他打法，还需要换先手、换对手测试。

<details>
<summary><b>查看每组胜负记录</b></summary>

| 训练局数 | O 胜 | X 胜 | 平局 |
| ---: | ---: | ---: | ---: |
| 1–5,000 | 1,464 | 676 | 2,860 |
| 5,001–10,000 | 1,168 | 240 | 3,592 |
| 10,001–15,000 | 1,105 | 319 | 3,576 |
| 15,001–20,000 | 1,081 | 293 | 3,626 |
| 20,001–25,000 | 32 | 10 | 4,958 |
| 25,001–30,000 | 0 | 0 | 5,000 |

</details>

<details>
<summary><b>本地训练与复现</b></summary>

在项目根目录运行以下命令。

```bash
python -m pip install numpy matplotlib pillow
python animation.py
```

[animation.py](animation.py) 训练双方并生成原版 `final_match.gif`。[OOXX.py](OOXX.py) 可单独运行，生成 `OOXX_Training_Result.png`。

首页数据来自一次固定随机种子的训练，使用 NumPy 2.4.3、学习率 0.1，前 20,000 局探索率为 0.1，之后为 0。要复现这次运行，可执行：

```bash
python -c "import numpy as np, animation; np.random.seed(42); animation.main()"
```

首页动图与视频按该次对局重新绘制。按从左到右、从上到下的顺序将九格编号为 1–9，落子顺序为 **5 → 9 → 3 → 7 → 8 → 2 → 6 → 4 → 1**。

</details>

---

原始井字棋示例来自 B 站 **PenicillinLP**。本项目在训练统计图的基础上增加了智能体对战动画。
