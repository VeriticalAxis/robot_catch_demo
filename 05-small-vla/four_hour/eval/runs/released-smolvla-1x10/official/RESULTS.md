# LIBERO-Goal 正式闭环结果

策略 `released-smolvla-1x10` 已完成 500/500 个上游仿真回合，成功 391 次。每个回合单独重置，先预热 20 步，之后最多执行 300 个 20 Hz 动作。逐步检测官方成功条件。

| 任务 | 成功／完成 | 与上轮起点完全一致 |
| --- | ---: | ---: |
| open the middle drawer of the cabinet | 6/50 | 48/50 |
| open the top drawer and put the bowl inside | 43/50 | 49/50 |
| push the plate to the front of the stove | 50/50 | 47/50 |
| put the bowl on the plate | 48/50 | 47/50 |
| put the bowl on the stove | 48/50 | 48/50 |
| put the bowl on top of the cabinet | 39/50 | 48/50 |
| put the cream cheese in the bowl | 41/50 | 47/50 |
| put the wine bottle on the rack | 17/50 | 48/50 |
| put the wine bottle on top of the cabinet | 49/50 | 47/50 |
| turn on the stove | 50/50 | 48/50 |

逐回合按任务与编号查回官方原始数组，500/500 份回合记录中的原始状态 SHA-256 与相应官方行完全相同。开发曾使用的编号 0、1 在正式新环境中为 16/20，其余编号 2–49 为 375/480。起点完全一致指仿真状态、固定夹具位置与姿态、拼接后的双相机图像和八维手部观测的合并 SHA-256 相同。每个编号单独保存了动作数组、查询时的手部观测、输入摘要和终局证据。

![各任务按官方初态编号显示结果](trial-grid.png)

[冻结的模型及环境](../freeze.json) · [逐回合独立核验](audit.json) · [汇总](summary.json)
