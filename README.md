# so101_state_act

用 MuJoCo 模擬大量產生「不含影像」的示範資料，訓練 SO-101 夾方塊放紅框的 ACT 策略。

**目前用的是 v3：每段只做一顆方塊（一次夾取 + 放置）。**

- **ACT 的輸入**：6 個馬達角度 + 這一段要夾的那一顆方塊的資訊（8 個數字，見下面）。**沒有任何影像進 ACT。**
- **ACT 的輸出**：6 個馬達的目標角度 + **進度**（0 → 1），30 fps。
- **外面的程式（前處理 / 排程）**負責：拍照偵測方塊、選要夾哪一顆、選放到紅框哪一格、用 IK 算出手腕角度、判斷這一段做完了沒、再換下一顆。
- **示範來源**：so101_kinematics 的 IK 規劃器（跟實機 `run_real.py` / `record_auto.py` 同一套）在模擬裡執行。

## 流程（部署 / 模擬評估都一樣）

```
         ┌──────────────────────────── 外面的程式 ────────────────────────────┐
重複：   │ 1. 拍照 → ArUco 自我校正 + 方塊偵測（影像只在這裡用）                 │
         │ 2. 紅框外沒有方塊 → 結束                                           │
         │ 3. 選離手臂最近的方塊、紅框裡離手臂最近的空格                        │
         │ 4. IK 規劃器算出夾取 / 放下的 wrist_roll                             │
         │ 5. environment_state = [x, y, sin4yaw, cos4yaw, 夾取roll, 放下roll,   │
         │                         格子x, 格子y]                                │
         └──────────────────────────────────────────────────────────────────┘
                 │
                 ▼
         ACT：每一幀 (6 個馬達角度 + environment_state) → (6 個馬達指令 + 進度)
                 │
                 ▼
         這段結束 = 進度的「最大值」曾經 ≥ 0.9，而且手臂回到拍照姿勢（各關節 < 3°）停住 0.5 秒
                    （超過 20 秒還沒結束 = 逾時，一樣回到 1 重新拍照）
```

為什麼要看進度的「最大值」：一段的開頭和結尾，手臂都停在拍照姿勢、方塊資訊也一樣，ACT 看到的輸入完全相同，
所以只有外面的程式（記得這一段已經走到哪裡）能分辨「還沒開始」和「已經做完」。

## 資料格式（v3，`data/sim_pick_v3`）

LeRobot v3 資料集，**一段 = 一次夾取 + 放置**，30 fps，沒有影片。

| 欄位 | 維度 | 內容 |
|---|---|---|
| `observation.state` | 6 | 馬達角度（shoulder_pan … gripper） |
| `observation.environment_state` | 8 | 見下表（整段固定） |
| `action` | 7 | 6 個馬達指令 + `progress` |
| `cube_true` | 4 | 目標方塊的真實 x, y, sin4yaw, cos4yaw（分析用，訓練不會用到） |
| `segment` | 3 | 第幾次夾取、當時紅框外還有幾顆、偵測誤差 mm（分析用） |

`observation.environment_state`：

| 位置 | 內容 | 來源 |
|---|---|---|
| 0–1 | `x_mm, y_mm` | 這一段拍照偵測到的方塊位置（手臂座標，原點 = shoulder_pan 轉軸正下方桌面，+x 往前，+y 手臂左邊） |
| 2–3 | `sin(4·yaw), cos(4·yaw)` | 偵測到的 yaw（方塊每 90° 對稱，所以乘 4） |
| 4 | `grasp_roll_deg` | IK 規劃器夾取時用的 wrist_roll |
| 5 | `place_roll_deg` | IK 規劃器放下時用的 wrist_roll（讓方塊跟紅框平行） |
| 6–7 | `slot_x_mm, slot_y_mm` | 要放的紅框格子位置（含 `correction.place_xy_offset_mm`） |

為什麼要給手腕角度：規劃器會在幾個相差 90° 的手腕角度裡挑一個（方塊 90° 對稱、夾爪 180° 對稱），
方塊角度差一點點，選到的角度就可能跳 90°。只給 yaw 的話 ACT 學不會這個跳動，會學成兩個答案的中間值，夾歪 45°。

`progress`（`state_act/pick.py` 的 `PHASE_END`）依規劃器的動作階段標，階段內照時間線性增加：

| 階段 | 開始停住 0.3 s | to_cube | descend | open_max | approach | close | lift | to_place | lower | release | retreat | close_empty | rest | 結束停住 0.5 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 結束時的進度 | 0 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.42 | 0.60 | 0.65 | 0.72 | 0.78 | 0.82 | 1.00 | 1.00 |

**怎麼產生的**：配置跟 v2 一樣（任務區域切成約 30 mm 的 117 格 × 4 個 yaw 區間 × 16 輪，第 1 顆在格子內隨機位置與 yaw，
50% 機率再加第 2 顆，每次隨機相機）。IK 規劃器像實機一樣清空桌面：每次夾之前重新拍照、選最近的方塊和空格。
**每一次夾取存成一段，只存那顆方塊最後有放進紅框的。** 每個配置的紀錄在 `data/sim_pick_v3_gen_log.jsonl`。

結果：7,316 個配置、10,396 次夾取，存了 **10,221 段**（第 1 次夾取 6,934 段、第 2 次 3,251 段、第 3–4 次 36 段），失敗 175 次（1.7%）。每段 10.3–14.4 秒（中位數 11.6 秒）。偵測誤差中位數 0.9 mm（90% 在 1.7 mm 內）。117 格裡 114 格有資料；空的 3 格在手臂正前方（x ≈ 80–110 mm），停靠時夾爪擋住相機、偵測不到方塊。分佈圖：`python scripts/plot_dataset.py --root data/sim_pick_v3`。

## 1. 在 5070 Ti（或其他電腦）訓練

**只訓練不需要 so101_kinematics，也不需要 MuJoCo**，有 lerobot 就可以。資料集已經在這個 repo 裡（`data/`）。

### 安裝（RTX 50 系列要注意 PyTorch 版本）

RTX 5070 Ti 是 Blackwell（sm_120），**PyTorch 要用 CUDA 12.8 以上的版本**（`cu128`），舊版會出現
`no kernel image is available for execution on the device`。

```bash
git clone https://github.com/jun-long/so101_state_act.git ~/so101_state_act
conda create -n lerobot python=3.12 -y
conda activate lerobot
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/huggingface/lerobot.git ~/lerobot     # 這台電腦用的是 commit 8ec1a474d（0.7.1）
pip install -e ~/lerobot
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
# arch list 裡要有 sm_120
```

`--dataset.eval_split` / `--eval_steps`（驗證集）是 lerobot 官方功能，0.7.1 以上都有。

### 訓練

```bash
cd ~/so101_state_act
bash scripts/train_pick.sh                                       # 100k 步、batch 64、lr 1e-5 → outputs/train/act_pick
STEPS=100000 BATCH=128 LR=1e-4 NAME=act_pick_lr1e-4 bash scripts/train_pick.sh   # 對照組
```

| 變數 | 預設 | 說明 |
|---|---|---|
| `STEPS` | 100000 | 總步數 |
| `BATCH` | 64 | 5070 Ti（16 GB）放 128–256 都沒問題（模型很小，64 只用約 2.4 GB） |
| `LR` | 1e-5 | ACT 預設；輸入只有 14 個數字，1e-4 可能學得更快，建議兩個都跑比較 |
| `SAVE` | 5000 | 每幾步存一個 checkpoint，同時算一次驗證集 eval_loss |
| `NAME` | act_pick | 輸出 `outputs/train/<NAME>`，log `outputs/train_<NAME>.log` |

- 驗證集：最後 10% 的段落不拿來訓練，每 `SAVE` 步算一次 `eval_loss`（log 裡的 `step N: eval_loss=...`）。
- **一定要正規化 ENV**（腳本裡已經加了 `--policy.normalization_mapping`）：ACT 預設只正規化 VISUAL / STATE / ACTION，
  `environment_state` 會以原始 mm 數值（到 350）直接進模型，學不起來（v2 沒加的時候模擬成功率 22%，加了 59%）。
- 這台電腦（GTX 1080 Ti）batch 64 約 6 步/秒，100k 步約 4.8 小時。

## 2. 在模擬裡驗證（選最好的 checkpoint）

需要 so101_kinematics（`~/so101_kinematics`、`~/lerobot_new`，或設定 `SO101_KIN_ROOT`）和 MuJoCo。
訓練完把 `outputs/train/<NAME>` 和 log 複製回有模擬的電腦：

```bash
python scripts/validate_checkpoints.py outputs/train/act_pick --log outputs/train_act_pick.log --trials 40
```

- 每個 checkpoint 都跑**同一組** 40 個隨機配置（`--seed 2024`，1–2 顆方塊在任務區域內均勻隨機、隨機相機），用上面的完整流程。
- 最好的 = 放進紅框的方塊最多（同分比整段成功數，再比 eval_loss）。
- 輸出 `outputs/train/<NAME>/validation/summary.json`、`validation.png`。v3 另外記錄多做的段數（`extra_segments`）和逾時數。
- v3 模型會自動用 `eval_pick_policy.py`（看 `environment_state` 是 8 維），v2 模型用 `eval_sim_policy.py`。

單一模型、存影片：

```bash
python scripts/eval_pick_policy.py outputs/train/act_pick/checkpoints/090000/pretrained_model --trials 20
python scripts/eval_pick_policy.py <model> --trials 4 --seed 2024 --video --out outputs/eval_pick/demo
```

用 IK 規劃器本身當「策略」跑同一個流程（同樣的進度判斷結束）：測試的 8 組全部成功、每段都正常結束、沒有多夾，
這就是 ACT 能達到的上限。

## 3. 重新產生資料

```bash
python scripts/gen_pick_dataset.py --dry-run                          # 只算配置數
python scripts/gen_pick_dataset.py --rounds 16 --workers 10           # 約 7,300 個配置 → data/sim_pick_v3
python scripts/gen_pick_dataset.py --rounds 16 --workers 10 --resume  # 中斷後接續
python scripts/plot_dataset.py --root data/sim_pick_v3                # 方塊分佈圖 → outputs/sim_pick_v3_heatmap.png
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `--rounds` | 16 | 跑幾輪（每輪 117 格 × 4 個 yaw 區間） |
| `--seed` | 3 | 配置的亂數種子（v2 用 0，所以位置不會重複） |
| `--p-two` | 0.5 | 加第 2 顆的機率 |
| `--workers` | 8 | 平行的模擬數 |
| `--limit` | — | 只跑前 N 個配置（測試用） |

## 程式

| 檔案 | 用途 |
|---|---|
| `state_act/pick.py` | v3：environment_state 編碼、進度標記、外面的程式選方塊 / 格子、錄製每一次夾取 |
| `state_act/sim.py` | MuJoCo 場景（so101_kinematics）、任務區域、取樣、v2 錄製 |
| `state_act/common.py` | 共用設定、v2 的 environment_state 編碼 |
| `scripts/gen_pick_dataset.py` | 產生 v3 資料集 |
| `scripts/train_pick.sh` | 訓練 v3 |
| `scripts/eval_pick_policy.py` | v3 模擬評估（完整流程 + 進度判斷結束） |
| `scripts/validate_checkpoints.py` | 每個 checkpoint 模擬驗證，選最好的 |
| `scripts/plot_dataset.py` | 資料集方塊分佈圖 |
| `scripts/gen_sim_dataset.py`, `eval_sim_policy.py`, `viz_episodes.py` | v1 / v2（整段只給第一幀座標） |

## 資料集

| 資料集 | 段數 | 說明 |
|---|---|---|
| `data/sim_pick_v3` | 10,221（3,603,686 幀，約 33 小時） | **v3**：一段 = 一次夾取，輸入 = 目標方塊 + IK 手腕角度 + 格子，輸出含進度 |
| `data/sim_state_act_v2` | 3,344 | v2：一段 = 整個配置（1–2 顆），輸入 = 第一幀兩顆方塊座標 |
| `data/sim_state_act` | 367 | v1：格點 × 固定 4 個 yaw |

v2 的結果（同一組 40 個配置）：最好的 checkpoint 放進 32/54 顆。主要問題是放完還會一直夾、第二顆分不清、手腕角度學成中間值，
所以改成 v3。

## 注意

- 準確度的上限是座標偵測和 IK 規劃器：ACT 學的是模仿規劃器，不會比規劃器更準。
- 手臂正前方（x < 90 mm）停靠時夾爪會擋住相機，偵測的 yaw 比較不準。
- 模擬參數用 so101_kinematics 的 `config/project.json`；實機部署前要用實機的 offset。
- 實機部署的程式（把 run_real 的 IK 執行換成 ACT）還沒寫，流程跟 `eval_pick_policy.py` 一樣。
