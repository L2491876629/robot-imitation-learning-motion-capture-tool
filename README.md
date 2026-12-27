# 机器人模仿学习动作采集工具

离线工具：原片索引 → 质检与候选同步 → 三视角人体和足球 → 三维诊断 → K1 运动学试转 → AMP 文件回读。另保留单目与 BODY_25 低扑路线。**不是训练器，不控制真机。文件能读不代表动作可用。** 代码与数据分离，本仓不分发视频、权重、机器人模型、个人路径或私有训练环境。

## 目录和接口

|路径|作用|
|---|---|
|`pipeline.py`|多机位入口；必须显式传外部 `--data`，禁止 Python -O|
|`multicam/build_manifest.py`、`qc_sync.py`、`align_windows.py`、`export_windows.py`|建表副本、解码/两两互相关、时间窗与导出。保留原始 PTS，导出单独副本。|
|`multicam/side_*.py`|三视角试验 v1：二维、几何、独立检查、叠加、验证|
|`multicam/refine.py`、`k1_probe.py`、`verify_amp.py`|v2 稳健拟合、短窗 IK、真实 AMP 读回；全部隔离，不发布|
|`multicam/bundle.py`|仅复制指定场次两类已导出视频，核验 ZIP64 和成员哈希|
|`motion.py`、`motion.cmd`、`lib/`|原单目、BODY_25、低扑重定向、预览和跟踪加载器验证|
|`profiles/`、`tasks/`、`registry.json`|机器人、原任务及注册映射；多机位侧移不是低扑注册项|
|`tools/`、`tests/`|WSL 启动、历史场地图重绘、合成及入口回归|
|`docs/`|[原工具手册](docs/使用手册.md) · [多机位设计](docs/多机位设计.md) · [登记表](docs/素材登记模板.md)|

## 首先检查

在工具仓根运行，Python 3.11+ 标准库即可做索引检查。数据根示例 `/mnt/d/CQuick运动数据库`，可换任意独立绝对路径。工具不自动创建原片或下载模型。

```bash
python pipeline.py --help
python -m unittest discover -s tests
python pipeline.py --data /mnt/d/CQuick运动数据库 audit
```

检查 manifest 唯一键、相对路径、文件大小；不等同于全库哈希验证。Windows 用 `python pipeline.py --data D:/CQuick运动数据库 audit`。Ubuntu 需可执行的 `ffmpeg`、`ffprobe`。视频阶段使用 Python 3.11+ 与 `python -m pip install -r requirements-video.txt`，可在独立 Windows 虚拟环境运行。姿态与 IK 使用独立 Python 3.10 环境，在已激活的新环境用 `python -m pip install -r requirements.lock`；另备 [MediaPipe Lite 模型](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) 到 `~/robot_motion_reference/models/pose_landmarker_lite.task`，自备合法 K1 XML 和网格，路径按 `profiles/booster-k1.json`。AMP 验证仅用已安装 booster_mjlab 的训练解释器。依赖版本为本地验证组合，非所有平台安装保证。

## 三视角样例复跑（WSL，工具仓根）

已备数据需 `00_Metadata/manifest.csv`、`01_Raw/videos/场次/分类/动作/机位.mp4`、`06_QualityControl/reports/1220_v1/windows.csv`、`00_Metadata/calibration/20261220_v1/intrinsics.json`。v2 还需 v1 缓存、几何及轨迹。按真实采集配置调整，不能把本场的角度、机位号、ROI 或校准值套给下一场。

```bash
~/robot_motion_reference/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 side_check
~/robot_motion_reference/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 refine
~/robot_motion_reference/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 k1_probe
~/cquick_mjlab/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 verify_amp
```

依次应看到输入及掩码统计、固定机位交叉误差、试转片段和排除数、`MotionFile PASS`。refine 更新 v2 自动结果；人工记录另存。`k1_probe` 只取肢体连续可见 ≥30 帧的区间，每隔一帧取一次，要求采样接近 30 Hz，不补帧、不拉长。根平移按腿长比缩放，脚底高度近似修正，非物理跟踪。`verify_amp` 创建临时 CSV，按真实加载器表头检查关节顺序、厘米/度与米/弧度、姿态、帧率，退出即清临时文件。禁止直接将 HOLD 加入专家目录。

### 从原始切片开始（仅在新数据根或已备份副本）

当前多机位程序是本场适配，不是全自动新场次向导。先在 `build_manifest.py` 核场次名；每组 01–05，文件名如 `02.mp4`。`build_manifest` 输出 `manifest.new.csv`，人工核对并保留授权列再启用为 manifest.csv。五机质检与导出沿用该场固定组数和状态断言，新场次需另配清单、总数、输出版本和参数；切勿为通过断言篡改数据。

```bash
python pipeline.py --data /mnt/d/CQuick运动数据库 build_manifest
python pipeline.py --data /mnt/d/CQuick运动数据库 --write-v1 qc_sync
python pipeline.py --data /mnt/d/CQuick运动数据库 --write-v1 align_windows
python pipeline.py --data /mnt/d/CQuick运动数据库 --write-v1 export_windows
```

上面视频阶段用 PyAV 环境。确认窗口并准备标定，再换姿态环境：

```bash
~/robot_motion_reference/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 side_capture
~/robot_motion_reference/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 --write-v1 side_fuse
~/robot_motion_reference/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 --write-v1 side_evaluate
~/robot_motion_reference/.venv/bin/python -B pipeline.py --data /mnt/d/CQuick运动数据库 --write-v1 side_review
```

复用已有原始提取缓存会检查源、模型、脚本版本和偏移；`--write-v1` 是允许更新旧自动产物的显式开关，不是备份。先用 `side_capture 067 105` 检查指定片段。`side_capture` 固定 066–106 和 02/04/05；`side_fuse` 还需匹配本场实测 C，`refine` 用奇数组拟合，偶数组比较。更改相机、分辨率、裁切、模型须新开版本重验。`tools/draw_cameras.py` 是本场图，需输出目录及中文字体。其他机型先核关节与资产，不沿用本场尺度。

## 原有工具与发布

PowerShell 在仓根执行 `.\motion.cmd list`、`.\motion.cmd doctor`；独立 WSL 入口 `~/robot_motion_reference/.venv/bin/python -B motion.py list`。`runs/` 是本地回归，不进入 Git。对外提供源码前核实授权、提交身份与 LICENSE，检查 `git status --short -uall`，任何原片、模型、生成结果、私有说明都不应出现。使用干净副本运行 tests。暂未指定开源许可，不能据依赖许可推定本项目已开源。