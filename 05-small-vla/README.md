# 小型机械臂策略训练与评测

2026 年 12 月 3 日，在配有 RTX 3060 Laptop 6 GB 的电脑上，**本机从随机权重训练的 PoseFlow 在 LIBERO-Goal 完成 473/500 个仿真回合（94.6%）**。十项任务使用同一套权重，每项均超过八成。此前沿用 256M 视觉语言模型的路线，在相同任务与初态编号上从 160/500 提高到 266/500。两者的网络、动作表示和训练方式均不同。[逐任务成绩](four_hour/results/comparison.json)

## 怎样训练

1. **按整条示范划分数据。** 十项任务各用 40 条专家示范训练，另留 4 条做离线验证，共 400 条训练、40 条验证。每条示范提供外部相机和腕部相机的画面、英文指令、末端位置和朝向、双指读数以及专家控制量。划分文件列出每条示范的编号，原始 HDF5 文件按 SHA-256 校验。[示范划分](libero_track/goal40/dataset.json) · [数据版本和校验值](libero_track/goal_manifest.json)
2. **先学习从观测预测专家动作。** 从随机初始化的 178 万参数卷积网络开始，融合双路图像、指令词和手部传感，用示范里的后续动作与位移监督训练 9,000 步，耗时 4 分 50 秒。这一步给后续网络提供视觉、语言和手部特征。[第一阶段配置](four_hour/learned/runs/cnn01/recipe.json) · [训练代码](four_hour/learned/train.py)
3. **再学习末端应该到哪里。** 在同一组示范上，将专家控制换算为相对于当前手部的位姿目标。PoseFlow 继承第一阶段的特征，同时训练直接回归头和条件流匹配头，预测未来 16 个控制步的末端位姿与夹爪状态。共 5,489,296 个参数，训练 16,000 步，耗时 13 分 57 秒。离线留出窗口上，位置目标 RMSE 为 1.83 cm，夹爪方向正确率为 95.5%。[第二阶段配置](four_hour/learned/runs/poseflow01/recipe.json) · [训练代码](four_hour/learned/train_flow.py) · [留出指标](four_hour/learned/runs/poseflow01/step-16000.pt.json)
4. **执行时用实测手部状态纠偏。** 策略每四个控制步重新看图、规划目标，每一步都用当前手部状态算出三维平移、三维旋转和一维夹爪命令。仿真以 20 Hz 执行，回合中权重固定。两段训练共 18 分 47 秒，计入数据处理、模型选择和仿真后，PoseFlow 在实验开始后约 1 小时 47 分跑完 500 回合。[实际运行的 CPU 策略](four_hour/learned/numpy_flow.py) · [冻结配置](four_hour/eval/runs/poseflow01-16000-compact/freeze.json)

## 闭环结果

每项任务重置到 50 个官方初态，预热 20 步，随后最多执行 300 步，由 LIBERO 逐步检查任务的成功条件。每项的编号 0、1 曾用于本轮模型选择，正式评测从头重跑全部编号。下表单列其余 480 个初态。这些任务和编号在上一轮实验已有记录。五套策略各跑 500 回合，2,500 个回合在四小时时限内完成，耗时约 2 小时 15 分。[正式评测清单](four_hour/eval/OFFICIAL.md) · [逐编号初态校验](four_hour/eval/official-state-ids.json)

| 策略 | 正式任务成功率 | 本轮选型未用的 480 个初态 |
| --- | ---: | ---: |
| 本机从零训练 PoseFlow | **473/500（94.6%）** | **454/480** |
| 400 条本地示范检索搭配手部反馈 | 472/500（94.4%） | 453/480 |
| 256M SmolVLM 加本机训练的连续动作修正头 | 266/500（53.2%） | 256/480 |
| 公开 SmolVLA 权重，接收任务原句 | 391/500（78.2%） | 375/480 |
| 公开 MINERVA 权重，固定指令映射到任务编号 | 486/500（97.2%） | 466/480 |

PoseFlow 成绩最低的两项是开上层抽屉并放碗（42/50）、把酒瓶放到架上（43/50）。把碗放到炉台完成了 50/50。仓库保留五套策略的逐回合成败、步数与初态摘要，以及 PoseFlow 一次成功和一次失败的动作与重放画面。[PoseFlow 分项明细](four_hour/eval/runs/poseflow01-16000-compact/official/RESULTS.md) · [成功与失败的双相机回放](four_hour/eval/runs/poseflow01-16000-compact/official/playback/RESULTS.md)

![十项任务中各策略的闭环成功数，每项满分 50](four_hour/results/ten-tasks.png)

## 和视觉语言模型微调有什么关系

早期实验借鉴了 Galaxea G0.5 用视觉语言模型生成动作词的思路，在较小的 SmolVLM-256M 上训练离散动作词。它在 LIBERO-Goal 的历史成绩为 160/500（32.0%）。本轮固定原基座和已有离散首选动作，用相同 400 条示范训练约 140 万参数的连续动作修正头，5,500 步后达到 266/500（53.2%），提高 21.2 个百分点。PoseFlow 的 94.6% 来自上文的独立小网络。当前评测覆盖同套件内的初态变化，PoseFlow 在真机、陌生箱体和新任务上的成功率仍待测量。[历史逐项计数](libero_track/rounds/r04-256m-goal-ar/official-50-supplemental/audited-results.json) · [修正头正式成绩](four_hour/eval/runs/r04-refined-5500/official/RESULTS.md) · [各训练路线的学习曲线](four_hour/results/training.png)

在四个相同的起始场景，回放原指令动作时，碗四次都到了原目的地。把指令中的盘子与炉台对调后，同一套 PoseFlow 权重四次都把碗放到了新目的地。这个网络按词聚合指令，交换同一句里的主客体时，四例首动作分量的最大变化仅约 9×10⁻⁸。另一次离线纠正实验拿回机器人执行数据、由教师标注后更新 CNN，开发成绩前后均为 19/20，成功和失败的具体回合发生了变化。[目的地互换](four_hour/learned/language/physical/word-swap/summary.json) · [主客体互换](four_hour/learned/language/role-order.json) · [纠正训练的逐例结果](four_hour/learned/corrections/development-comparison.json)

## 复查权重与训练

正式评测使用可直接在 CPU 加载的 NumPy 权重。PyTorch 检查点可用于继续训练。两种实现已在 20 条留出序列的 1,594 步动作上对齐，六维运动分量最大绝对差约 2.4×10⁻⁶，夹爪方向全部一致。[CPU 权重和词表](four_hour/learned/runs/poseflow01-compact/) · [PyTorch 检查点](four_hour/learned/runs/poseflow01/step-16000.pt) · [两种实现的数值核验](four_hour/learned/runs/poseflow01-compact/parity.json)

在本项目目录 `05-small-vla` 下执行，先用已保存的上层抽屉回合复算第一条七维命令。需要 Python 3.11、NumPy、Pillow 和 SciPy。

```shell
python four_hour/check_first_action.py
```

如需从头训练，在单独的克隆中执行下列命令。预处理需要 h5py，训练使用支持 CUDA 的 PyTorch，本机版本为 2.9.1+cu128。下载器选择固定版本的十个 Goal 示范文件，共约 6.37 GB，准备阶段会按上面的划分生成本地训练数组。第一阶段生成的 `cnn01/step-09000.pt` 是第二阶段读取的初始化权重。[数据下载与校验代码](libero_track/fetch_public.py)

```shell
python libero_track/fetch_public.py --tasks all
python four_hour/learned/prepare.py
python four_hour/learned/pose_targets.py
python four_hour/learned/train.py --name cnn01 --augment
python four_hour/learned/train_flow.py --name poseflow-retrain
python four_hour/learned/export_flow.py --checkpoint four_hour/learned/runs/poseflow-retrain/step-16000.pt --destination four_hour/learned/runs/poseflow-retrain-compact
```
