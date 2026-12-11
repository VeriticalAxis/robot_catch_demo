# PoseFlow 正式回合的四阶段相机重放

选取同一初态编号下的一次成功和一次失败。每组照片都在新建的上游 LIBERO 环境中，从原官方初态重新开始，逐步施加已经保存的七维动作。机械臂没有重新查询策略。每个时刻左图来自外部相机，右图来自腕部相机。

### 拉开上层抽屉并放入碗，编号 0

第 74 步可见抽屉已拉开，第 161 步腕部相机接近碗；第 248 步首次满足官方目标。重放也首次在第 248 步成功。起点综合摘要、末态物理摘要和末帧双相机加手部观测摘要均逐字节匹配正式记录。[正式回合](../open_the_top_drawer_and_put_the_bowl_inside/trial-00.json) · [实际动作](../open_the_top_drawer_and_put_the_bowl_inside/trace-00.npz) · [重放核验](open_the_top_drawer_and_put_the_bowl_inside/00/verification.json)

![抽屉放碗成功回合在第0、74、161、248步的双相机视图](open_the_top_drawer_and_put_the_bowl_inside/00/recorded-actions.png)

### 奶油奶酪放入碗，编号 0

第 195 步腕部相机能看到蓝色包装与碗；第 300 步包装留在盘子旁，任务到达动作上限。原始与重放过程均未满足奶酪在碗内的官方条件。起点、最终物理状态、最终双相机及手部观测的摘要全部匹配。[正式回合](../put_the_cream_cheese_in_the_bowl/trial-00.json) · [实际动作](../put_the_cream_cheese_in_the_bowl/trace-00.npz) · [重放核验](put_the_cream_cheese_in_the_bowl/00/verification.json)

![奶酪入碗失败回合在第0、90、195、300步的双相机视图](put_the_cream_cheese_in_the_bowl/00/recorded-actions.png)
