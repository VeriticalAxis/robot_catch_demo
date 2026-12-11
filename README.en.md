# Robot Manipulation and Policy Learning in Simulation

[简体中文](README.md) · **English**

## Latest experiment · Learning robot manipulation from demonstrations

Given the instruction “open the top drawer and put the bowl inside,” how does the arm decide what to do next? We trained PoseFlow, a 5.49-million-parameter policy, from scratch on 400 expert demonstrations. It uses the English instruction, external and wrist camera images, and hand sensors to predict 16 steps of end-effector poses and gripper commands. It looks at the scene again every four steps and adjusts each command using the measured hand pose.

One set of weights completed **473 of 500 simulated LIBERO-Goal trials (94.6%)** across ten tasks. The arm opened the top drawer and placed the bowl inside in 42 of 50 trials. The replay below shows a successful trial that reached the goal at step 248. [Training report and weights](05-small-vla/README.md) · [Results by task](05-small-vla/four_hour/eval/runs/poseflow01-16000-compact/official/RESULTS.md) · [Success and failure replays](05-small-vla/four_hour/eval/runs/poseflow01-16000-compact/official/playback/RESULTS.md)

![External and wrist camera views of the drawer-and-bowl task at steps 0, 74, 161 and 248](05-small-vla/four_hour/eval/runs/poseflow01-16000-compact/official/playback/open_the_top_drawer_and_put_the_bowl_inside/00/recorded-actions.png)

## Vision-Guided Picking and Conveyor Sorting in MuJoCo

Enter `蓝色方块` (“blue cubes”) to have a two-finger gripper pick matching objects from a moving conveyor. A fixed overhead camera tracks the objects. The gripper follows each target as it lowers and closes, then places it on a four-slot tray. The belt keeps moving throughout the pick, and the simulation swaps in an empty tray when all four slots are full.

![Conveyor replay. The overhead view circles matching blue cubes in yellow. The side view shows the gripper following, grasping, and placing a cube.](results/en/conveyor-sorting.gif)

The belt moves at **13 mm/s**, with about **102 mm** between incoming objects. The lower-right indicator shows the current action. The pick count updates when the camera confirms placement on the tray.

## Continuous sorting results

Each run used the same incoming sequence (random seed 7) and a single sorting instruction. After placement, the experiment independently checked the number and properties of the objects on the tray against the simulator state.

| Sorting instruction | Simulated time | Correctly collected | Nonmatches passed | Tracked matches missed | Tray changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blue cubes | 160 s | 6 | 15 | 0 | 1 |
| Red balls larger than 40 mm | 115 s | 2 | 12 | 0 | 0 |
| All objects | 100 s | 13 | 0 | 0 | 3 |

The pass and miss counts cover objects the camera had already started tracking. Measuring how many incoming objects the camera missed entirely would require an independent count at the belt entrance. [Conveyor trial data](results/conveyor_trials.csv)

## From camera image to finger placement

The tabletop demo generates eight balls and cubes in a random layout. Given `抓最小的蓝色方块` (“pick the smallest blue cube”), it estimates color, shape, size, and position from an unlabeled overhead RGB image. The two panels below show the same instant. The yellow circle marks the selected cube, V7. The green boxes show where the fingertips will descend. When neighboring objects block the approach, the gripper can rotate its wrist or move an obstruction and look again. [Synchronized replay of three approaches](results/en/crowded_relocation.gif)

![Overhead camera image and grasp plan. The two green finger positions sit on opposite sides of the selected blue cube, V7.](results/en/vision-pick.png)

The side view shows the moment of contact. The fingertips close around the cube **3 mm** above the table with a **44 mm** gap. After the lift, the fingertips are **118 mm** above the table and the gap is still **44 mm**.

![Three side views of the same grasp show the approach, contact, and lift, with measured fingertip height and spacing.](results/en/gripper-side.png)

For `抓最滑的球` (“pick the slipperiest ball”), the gripper tests the candidates one at a time. It lightly grips each ball and slides its finger pads upward, then estimates friction from the simulated contact forces before choosing a ball. [Friction-probing replay](results/probe-friction.gif)

## Benchmark results

![Three simulation benchmarks compare fixed and load-adjusted grip force, three obstacle-handling strategies, and simulator-state versus RGB-based picking.](results/en/benchmark-summary.png)

- **Grip force.** Across the same 20 combinations of mass and friction, the gripper delivered 5 of 20 objects with a fixed force and 20 of 20 when it adjusted the force to the load. [Grip-force trials](results/trials.csv)
- **Picking in clutter.** With a fixed wrist orientation, the gripper placed the target without disturbing its neighbors in 10 of 20 layouts. Wrist rotation raised this to 15 of 20. In the five layouts where both approaches were blocked, the rotation-only strategy stopped safely every time. Allowing the gripper to move an obstruction brought the total to 20 of 20, including all five blocked layouts. [Clutter trials](results/crowded_trials.csv)
- **Picking from RGB alone.** The simulator-state baseline completed 50 of 50 layouts. Using only overhead RGB for target selection, the gripper autonomously selected and placed the correct object in 47 of 50 layouts, with zero wrong picks. It stopped once when object outlines merged and asked the user to select a target twice when sizes were too close to distinguish. Across 392 objects in the 49 initial images that passed detection, the 95th-percentile error in the estimated center position was **0.405 mm**. [Vision trials](results/vision_trials.csv)

These results come from a calibrated orthographic camera, fixed lighting, and uniformly colored balls and cubes. The experiments use simulator state for the baseline and for offline scoring. Camera perspective and latency, physical grip forces, and real conveyor throughput still need to be measured on hardware.

## Run on Windows

Open PowerShell in the repository root. For a first-time setup, use Python 3.11 with Tkinter. If the repository's virtual environment already has the dependencies, run just the last line.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pick.py --conveyor
```

Paste `蓝色方块` (“blue cubes”) into the input box and click **开始分拣** (“Start sorting”). The conveyor uses local rules for color, shape, and size. The tabletop demo uses Ollama for free-form Chinese instructions. Download its model with `ollama pull qwen3.5:2b-q4_K_M`, or enter an on-screen object ID directly in tabletop mode.

| To try | Run from the repository root |
| --- | --- |
| RGB-only tabletop picking with a close-up side view | `.\.venv\Scripts\python pick.py --vision` |
| Side-by-side replay of fixed orientation, wrist rotation, and obstacle relocation | `.\.venv\Scripts\python pick.py --crowded` |
| Random dense layouts, Chinese instructions, and friction probing | `.\.venv\Scripts\python pick.py --gui` |
| Repeat the 50-layout vision benchmark | `.\.venv\Scripts\python vision_eval.py` |
| Run the regression tests, including GUI tests | `.\.venv\Scripts\python -m unittest discover -v` |

The experiment guide covers the model settings, grip-force formula, reproduction commands, and acceptance criteria. [Experiment guide (Chinese)](EXPERIMENTS.md)

The implementation is split across the [gripper model](gripper.xml), [RGB perception and grasp planning](vision.py), and [conveyor tracking and sorting](conveyor.py).
