# SO-101 黑色方塊夾取 (ArUco + 二值化 + 官方 URDF IK)

```bash
conda activate lerobot
cd ~/lerobot_new
python scripts/sim_run.py                          # 模擬：4 個 marker 平貼桌面 (homography vs selfcal)
python scripts/sim_run.py --raise 2=40,1=40        # 模擬：marker 2、1 墊高 40 mm (DLT)
python scripts/mj_run.py                           # MuJoCo 物理模擬 1 回合 -> outputs/mujoco/episode_000.mp4
python scripts/mj_run.py --trials 40 --no-video    # MuJoCo 40 回合統計成功率
python scripts/mj_run.py --view --camera basic     # 開 MuJoCo 視窗即時看 (真實 P0 相機位置)
# 實機：完整步驟與「現象 -> 改哪個參數」見 RUN_REAL.md；所有參數在 config/project.json
python scripts/run_real.py --image data/real_frames/ep040_f0000.png   # 實機程式乾跑：照片 -> 規劃 (不接手臂)
python scripts/record_auto.py --num-episodes 20                      # IK 自動控制手臂錄 LeRobot 資料集 (ACT/VLA)，見 RUN_REAL.md 第 6 節
python scripts/run_real.py --camera 0 --dry-run                      # 接相機、不動手臂
python scripts/run_real.py --port /dev/ttyACM0 --camera 0            # 實機：半速，每顆問確認並停在方塊上方
python scripts/run_on_image.py figures/reference.png --save-basic       # 真實照片 -> calib/basic.json
python scripts/run_on_image.py data/real_frames/ep040_f0000.png         # 真實照片 -> 方塊座標 + 軌跡
python scripts/extract_dataset_frames.py ~/.cache/huggingface/lerobot/group1/pick_place_P0_backup86 --episodes 0-85
python scripts/compare_dataset.py                  # 目前流程 vs 86 筆錄製資料的夾取位置 -> outputs/compare_dataset/
python scripts/fit_base_from_dataset.py            # 用錄好的夾取資料擬合手臂底座位置
python scripts/read_joints.py --port /dev/ttyACM0  # 讀關節角度 (會關扭力!)
```

| 檔案 | 內容 |
|---|---|
| `config/project.json` | 所有參數：marker 量測 (marker frame)、手臂底座位置、紅框、動作高度 |
| `assets/so101/so101_new_calib.urdf` | 官方 SO-ARM100 URDF (關節零點 = lerobot 校正後的 0 度) |
| `pickcube/urdf_kin.py` | 讀 URDF 做正運動學 (numpy) |
| `pickcube/kinematics.py` | IK：夾取點位置 + 夾爪俯仰角，wrist_roll 對齊方塊角度，關節極限讀校正檔 |
| `pickcube/vision.py` | ArUco、homography / selfcal / DLT、二值化找方塊、視差修正、紅框偵測、遮掉手臂與 marker |
| `pickcube/planner.py` | 休息姿勢 → 方塊上方 → 下降 → 夾爪開到最大 → 夾 → 抬起 → 紅框 → 放 → 休息姿勢 |
| `assets/so101/mujoco/` | 官方 SO-101 MuJoCo 模型 (so101_new_calib.xml + STL) |
| `pickcube/mj_sim.py` | MuJoCo 場景：桌面貼圖 (ArUco/紅框)、30 mm 方塊、夾爪接觸墊、相機；lerobot 角度 <-> MJCF |
| `pickcube/pipeline.py` | 一張影像 -> marker / selfcal / 紅框 / 方塊 (真實與 MuJoCo 共用) |
| `scripts/mj_run.py` | 物理模擬全流程：算圖 -> 視覺 -> IK 規劃 -> 送關節指令 -> 檢查方塊是否在紅框內且立在桌上 (疊放不算成功)。紅框內分 2 個格位 (`planner.place_slots`)，從影像判斷哪格已有方塊 (`pipeline.slot_occupied`)，滿了就停，不疊放 |
| `scripts/run_real.py` | 實機全流程：休息姿勢拍照 -> 看畫面 -> 選方塊與紅框格位 -> 規劃 -> lerobot 送關節指令。預設半速、每顆先確認、停在方塊上方再確認；夾爪合上後讀值 < `gripper_holding_min` = 沒夾到，不搬直接回休息；Ctrl+C 停住再慢慢回休息。輸出 `outputs/real_run/<時間>/` (照片、疊圖、軌跡、log) |
| `pickcube/sim_scene.py` | 合成 640x480 影像 (真實 P0 相機 + 隨機移動/變焦的相機) |
| `outputs/sim_*/` | `summary.json`、`errors.png`、俯視圖、相機疊圖、關節曲線、`pick_place.gif`、`trajectory.json` |
| `outputs/real/` | 真實照片的偵測疊圖 (綠線 = 規劃好的夾取姿勢投影回影像) 與軌跡 JSON |

座標系：base frame 原點 = shoulder_pan 轉軸正下方桌面，+x 往前，+y 往手臂左邊 (畫面右邊)，+z 往上，單位 mm。
marker frame：原點 = ID3 黑框左上角，x 往畫面下方，y 往畫面右方。

## learning/：不用影像的 ACT（模擬示範資料 → 訓練 → 模擬驗證）
原本的 so101_state_act repo（保留 commit 歷史）。用 `pickcube/` 的 IK 規劃器在 MuJoCo 裡產生示範資料，訓練只吃關節角度 + 目標方塊資訊的 ACT。
資料集在 `learning/data/`；模型、影片、log 在 `learning/outputs/`（不進 git，模型自己複製）。說明見 [learning/README.md](learning/README.md)。

手臂校正檔：`robot.calibration_file`（`~/.cache/...`）存在就用它，沒有就用 `config/calibration/` 裡的副本（`robot.calibration_fallback`，不在 git 裡，要自己從有校正的電腦複製）。

## 不在 git 裡的資料夾
- `data/real_frames/`：從錄製資料集抽出的照片與關節角度，用 `python scripts/extract_dataset_frames.py ~/.cache/huggingface/lerobot/group1/pick_place_P0_backup86 --episodes 0-85 --last` 重建
- `outputs/`、`learning/outputs/`：所有腳本的輸出（模擬影片、疊圖、實機紀錄），執行時自動產生
