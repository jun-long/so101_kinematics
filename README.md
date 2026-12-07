# so101_state_act

用 MuJoCo 模擬大量產生「不含影像」的示範資料，訓練 SO-101 夾方塊放紅框的 ACT 策略。

- **輸入（observation）**：6 個馬達角度 `observation.state`，加上第一幀偵測到的方塊座標與 yaw `observation.environment_state`。
- **輸出（action）**：6 個馬達的目標角度，30 fps。
- **示範來源**：so101_kinematics 的 IK 規劃器（跟實機 `run_real.py` / `record_auto.py` 同一套）在模擬裡執行。
- **不用 RGB 影像**：相機只在第一幀用來偵測方塊（ArUco 自我校正 + 黑色方塊偵測），跟實機部署時一樣。

## 需求

- conda 環境 `lerobot`（lerobot 0.7.x，含 MuJoCo）
- **so101_kinematics repo**（模擬場景、視覺、IK 都在那裡）。程式依序找：
  1. 環境變數 `SO101_KIN_ROOT`
  2. `~/so101_kinematics`
  3. `~/lerobot_new`

  放在別的地方就設定：`export SO101_KIN_ROOT=/path/to/so101_kinematics`
- 參數一律讀 so101_kinematics 的 `config/project.json`（手臂、紅框、marker 位置）。

## observation.environment_state（10 個數字）

| 位置 | 內容 |
|---|---|
| 0–4 | 第 1 顆方塊（離手臂轉軸最近）：`x_mm, y_mm, sin(4·yaw), cos(4·yaw), present` |
| 5–9 | 第 2 顆方塊；只有 1 顆時全部是 0（`present = 0`） |

- 座標是手臂座標（原點 = shoulder_pan 轉軸正下方桌面，+x 往前，+y 手臂左邊，mm）。
- yaw 每 90° 對稱，用 `sin/cos(4·yaw)` 表示，±45° 不會跳動。
- 整段都是第一幀的偵測值（模擬相機拍照後偵測，有真實的偵測誤差）。真實位置另外存在 `cube_true`（訓練時不會用到）。
- 編碼程式：`state_act/common.py`。

## 1. 產生資料

```bash
conda activate lerobot
cd ~/so101_state_act
python scripts/gen_sim_dataset.py --dry-run                 # 只算網格點數與段數
python scripts/gen_sim_dataset.py --workers 8               # 1 輪 = 網格點 x 4 個 yaw
python scripts/gen_sim_dataset.py --workers 8 --rounds 3 --resume   # 補到 3 輪（換相機、換第 2 顆）
```

- **第 1 顆**：在 4 個 marker 中心圍成的範圍內，每 30 mm 一個格點（扣掉紅框、marker 附近、手臂底座），每點跑 4 個 yaw（相對 marker 邊 22.5 / 45 / 67.5 / 90°）。
- **第 2 顆**：50% 機率加入，放在另一個隨機格點（距離 ≥ 60 mm），yaw 隨機。
- **相機**：每段隨機位置、角度、焦距。手臂、紅框、marker 固定。
- **只存成功的段落**：兩顆都放進紅框、在桌面上；而且第一幀要偵測到每一顆方塊。
- 輸出：`data/sim_state_act/`（LeRobot v3 資料集）和 `data/sim_state_act_gen_log.jsonl`（每一段的紀錄，成功或失敗都有）。
- 中斷後加 `--resume` 接續，已經跑過的段落會跳過。

| 參數 | 預設 | 說明 |
|---|---|---|
| `--grid-mm` | 30 | 格點間距 |
| `--yaws` | `22.5,45,67.5,90` | 每個格點的 yaw（相對 marker 邊） |
| `--p-two` | 0.5 | 加第 2 顆的機率 |
| `--rounds` | 1 | 整個網格重複幾輪 |
| `--workers` | 4 | 平行的模擬數 |
| `--limit` | — | 只跑前 N 段（測試用） |

## 2. 訓練 ACT

```bash
lerobot-train \
  --dataset.repo_id=group1/sim_state_act --dataset.root=data/sim_state_act \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=64 --steps=50000 \
  --output_dir=outputs/train/act_state --job_name=act_state
```

ACT 在沒有影像時，會用 `observation.environment_state` 當輸入（lerobot 內建支援）。

## 3. 在模擬裡評估

```bash
python scripts/eval_sim_policy.py outputs/train/act_state/checkpoints/last/pretrained_model --trials 20
python scripts/eval_sim_policy.py <model> --trials 3 --video          # 存影片到 outputs/eval/
python scripts/eval_sim_policy.py <model> --trials 20 --true-state   # 給真實座標，看偵測誤差的影響
```

評估時方塊位置是**完全隨機**（不在訓練網格上），用來看有沒有學會內插。

## 注意

- 模型只看第一幀的座標，中途方塊被撞歪或沒夾到，它不知道（只能從夾爪角度判斷有沒有夾到）。
- 準確度的上限是座標偵測的準確度：模型學的是模仿 IK 規劃器，不會比規劃器更準。
- 模擬參數用 so101_kinematics 的 `config/project.json`；實機部署前要用實機的 offset。
