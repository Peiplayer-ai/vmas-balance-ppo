# Balance多智能体强化学习复现与改进

## 1、仓库简介

在VMAS Balance场景中实现并比较CPPO、MAPPO和IPPO。CPPO用联合观测控制全体智能体，MAPPO让各智能体依据局部观测行动、用联合观测估计价值，IPPO的策略网络和价值网络都使用局部观测。

改进实验模拟目标坐标每5步更新一次。目标在一回合内固定，缓存最近收到的目标坐标后，即使本步缺少更新，也可以用当前货物位置计算相对坐标。两个MAPPO缺测条件都接收目标更新标记，并使用完整联合观测估计价值。固定场景评估中，缓存组相对补零组的平均到达率从20.30%升到23.15%，10个种子中有6个提高。

## 2、数据来源

训练数据由VMAS在线生成。Balance场景有4个智能体。仓库包含三种算法在200步和400步上限下的训练记录及交叉评估结果。新运行的三算法对照默认使用400步，目标缺测实验默认使用200步。每个方法或改进条件使用10个训练种子，每个种子训练400轮，每轮采样60000环境步。训练完成后，各策略在同一批200个初始场景中评估，记录累计回报、到达、落地和超时。回报按每步智能体平均奖励累加，落地和到达同时发生时计为落地。

- [VMAS论文及图4(c)](https://arxiv.org/pdf/2207.03530#page=12)
- [实验使用的VMAS源码包](https://codeload.github.com/proroklab/VectorizedMultiAgentSimulator/zip/334fb228ebbf94f99c7e6e047a95d5ce9f47c364)

## 3、目录结构

- `balance/settings.py`定义实验预算、环境和PPO参数。`balance/env.py`封装并行仿真、回合重置和策略评估。
- `balance/policies.py`定义三种算法的策略网络与价值网络。`balance/goal_observation.py`实现目标更新标记、缺测补零和目标坐标缓存。
- `balance/run.py`训练和评估单个种子，`balance/batch.py`批量训练，`balance/reevaluate.py`用200步训练权重做400步复评，`balance/summary.py`汇总指标及学习曲线。
- `results/`和`results_400/`分别保存200步和400步训练的配置、逐轮记录、逐场景评估和启发式基线。`evaluation.csv`使用训练时的步数上限，`evaluation_400.csv`和`evaluation_200.csv`分别对应另一种评估上限。200步训练的目录含权重，400步归档只含配置与实验记录。
- `results_400/horizon_comparison.csv`汇总三种算法的12组对照，每行含10个种子各200个场景，三项结局均为0到1之间的比例。`layouts.csv`按行从0编号，对应评估记录中的`scenario`，记录初始距离、货物位置和目标位置。
- `results_target_comparison/`保存两种目标缺测处理方式的200步训练记录、权重、评估结果及`paired_differences.csv`。逐种子差值为缓存组减去补零组。
- `balance/heuristic.py`在相同的横梁与目标位置下对照货物随机放置和居中放置，检查启发式策略的累计回报与支撑状态。

## 4、运行与复现

使用Linux、Python 3.10和PyTorch 2.4.1（CUDA 11.8）。从上面的链接下载VMAS源码包，保存为`vmas-source.zip`，在仓库根目录执行以下命令。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install pip==23.3.2 setuptools==65.5.0 wheel==0.38.4
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-build-isolation -r requirements.txt vmas-source.zip
```

```bash
# 训练单个MAPPO种子
python -m balance.run mappo --seed 0 --horizon 400 --output reruns/single_400

# 以400步回合上限批量训练并评估三种算法和启发式基线
python -m balance.batch --devices 0 --horizon 400 --output reruns/baselines_400

# 复现200步的三算法对照
python -m balance.batch --devices 0 --horizon 200 --output reruns/baselines_200

# 批量训练并评估两种目标缺测处理方式
python -m balance.batch --target-comparison --devices 0 --horizon 200 --output reruns/target_comparison_200
```

`--devices`接受一个或多个GPU编号。新结果写入`reruns/`下对应的实验目录。400步训练的权重会分别生成`evaluation_200.csv`和`evaluation.csv`，对应200步和400步评估。200步训练先生成独立的200步评估`evaluation.csv`，再用以下命令加载三个算法各10个种子的`model.pt`，在CPU上对同一批200个场景做400步复评。

```bash
python -m balance.reevaluate --results reruns/baselines_200
python -m balance.summary --results reruns/baselines_200 --compare-with reruns/baselines_400
```

每个种子目录的复评结果写入`evaluation_400.csv`。交叉对照表写入`reruns/baselines_400/horizon_comparison.csv`。200步指标取独立评估，论文记录了1个IPPO场景与400步轨迹截断结果的结局差异。

用随仓库提供的权重复评时，先复制`results/`，再指定副本目录。`--methods`和`--seeds`可缩小复评范围，如只验证IPPO的种子0。`--overwrite`用于显式替换副本中已有的400步复评CSV。

```bash
mkdir -p reruns
cp -r results reruns/archived_baselines_200
python -m balance.reevaluate --results reruns/archived_baselines_200 --methods ippo --seeds 0 --overwrite
```

用现有CSV复算汇总表和学习曲线无需训练或复评。

```bash
python -m balance.summary --results results
python -m balance.summary --results results_400
python -m balance.summary --results results --compare-with results_400
python -m balance.summary --results results_target_comparison --target-comparison
```


在CPU上复测官方启发式策略时，运行以下命令。

```bash
python -m balance.heuristic
```

主实验按论文场景描述随机放置货物。4个智能体在200步内的平均回报为4.68，第200步有195个场景中所有智能体的下缘均高于横梁最高端点。只将货物改为居中放置后，平均回报为72.62，满足上述分离条件的场景为0。两组各200个场景均超时。居中放置只用于分析初始位置的影响。
