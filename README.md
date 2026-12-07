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
python scripts/gen_sim_dataset.py --dry-run --rounds 8          # 只算格子數與段數
python scripts/gen_sim_dataset.py --rounds 8 --workers 8        # v2：8 輪，約 3,600 段
python scripts/gen_sim_dataset.py --rounds 8 --workers 8 --resume   # 中斷後接續
python scripts/plot_dataset.py --root data/sim_state_act_v2     # 方塊分佈圖
```

**任務區域** = 4 個 marker 中心圍成的長方形，扣掉方塊實際放不進去的地方：
- marker 卡片：在 marker 座標中，離 marker 中心 46 mm 以內不放（22.5 + 方塊半對角線 21.2 + 2 mm，任何 yaw 都不會壓到）
- 手臂底座：離轉軸 110 mm 以內不放
- 紅框紙：紅框周圍不放

**v2 取樣（`--sampling cells`，預設，輸出 `data/sim_state_act_v2/`）**
- 任務區域切成約 30 mm 的方格（117 格）。
- 每一輪、每一格、每一個 yaw 區間（0–22.5 / 22.5–45 / 45–67.5 / 67.5–90°，相對 marker 邊）各跑一段：第 1 顆方塊在格子內**隨機位置**，yaw 在區間內**隨機**。
- 所以每一格每一輪都有 4 段，而且每輪都是新的位置和角度，不是重複同樣的點。
- **第 2 顆**：50% 機率加入，在任務區域內任意位置（距離第 1 顆 ≥ 60 mm），yaw 隨機。
- **相機**：每段隨機位置、角度、焦距。手臂、紅框、marker 固定。
- **只存成功的段落**：方塊都放進紅框、在桌面上，且第一幀偵測到每一顆方塊。

**v1 取樣（`--sampling grid`，輸出 `data/sim_state_act/`）**：第 1 顆固定在格點上，yaw 固定 22.5 / 45 / 67.5 / 90°。範圍較小，只覆蓋 117 格中的 76 格。

| 參數 | 預設 | 說明 |
|---|---|---|
| `--sampling` | `cells` | `cells` = v2，`grid` = v1 |
| `--grid-mm` | 30 | 格子大小 |
| `--yaw-bins` | 4 | v2：yaw 分幾個區間 |
| `--p-two` | 0.5 | 加第 2 顆的機率 |
| `--rounds` | 1 | 跑幾輪 |
| `--workers` | 4 | 平行的模擬數 |
| `--limit` | — | 只跑前 N 段（測試用） |

輸出：LeRobot v3 資料集，加上 `<資料集>_gen_log.jsonl`（每段成功或失敗的原因）。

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

選最好的 checkpoint（驗證集 loss + 模擬成功率）：

```bash
python scripts/validate_checkpoints.py outputs/train/act_50k --log outputs/train_act_50k.log --trials 40
```

單一模型：

```bash
python scripts/eval_sim_policy.py outputs/train/act_state/checkpoints/last/pretrained_model --trials 20
python scripts/eval_sim_policy.py <model> --trials 3 --video          # 存影片到 outputs/eval/
python scripts/eval_sim_policy.py <model> --trials 20 --true-state   # 給真實座標，看偵測誤差的影響
```

評估時方塊在**任務區域內均勻隨機**（同一個 seed = 同一組配置），跟訓練資料同一個範圍。

## 在其他電腦訓練

資料集（`data/`）已經放在這個 repo 裡，**只訓練不需要 so101_kinematics，也不需要 MuJoCo**，有 lerobot 就可以：

```bash
git clone https://github.com/jun-long/so101_state_act.git ~/so101_state_act
cd ~/so101_state_act
conda activate lerobot        # lerobot 0.7.x
lerobot-train \
  --dataset.repo_id=group1/sim_state_act_v2 --dataset.root=data/sim_state_act_v2 \
  --dataset.eval_split=0.1 --eval_steps=5000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=64 --steps=100000 --save_freq=5000 \
  --output_dir=outputs/train/act_v2 --job_name=act_v2 2>&1 | tee outputs/train_act_v2.log
```

（v1 資料集：把 `sim_state_act_v2` 換成 `sim_state_act`。）

**模擬驗證 / 產生新資料**才需要 so101_kinematics（`~/so101_kinematics`，或設定 `SO101_KIN_ROOT`）和 MuJoCo：

```bash
python scripts/validate_checkpoints.py outputs/train/act_v2 --log outputs/train_act_v2.log --trials 40
```

| 資料集 | 段數 | 說明 |
|---|---|---|
| `data/sim_state_act` | 367 | v1：格點 × 固定 4 個 yaw，1 輪 |
| `data/sim_state_act_v2` | 3,344（1,796,259 幀） | v2：117 格 × 4 個 yaw 區間 × 8 輪，位置與 yaw 隨機 |

## 注意

- 模型只看第一幀的座標，中途方塊被撞歪或沒夾到，它不知道（只能從夾爪角度判斷有沒有夾到）。
- 準確度的上限是座標偵測的準確度：模型學的是模仿 IK 規劃器，不會比規劃器更準。
- 模擬參數用 so101_kinematics 的 `config/project.json`；實機部署前要用實機的 offset。
