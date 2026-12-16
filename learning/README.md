# learning/：不用影像的 ACT（原 so101_state_act repo，已併入 so101_kinematics）

用 MuJoCo 模擬大量產生「不含影像」的示範資料，訓練 SO-101 夾方塊放紅框的 ACT 策略。

**目前用的是 v3：每段只做一顆方塊（一次夾取 + 放置）。**

- **ACT 的輸入**：6 個馬達角度 + 這一段要夾的那一顆方塊的資訊（8 個數字，見下面）。**沒有任何影像進 ACT。**
- **ACT 的輸出**：6 個馬達的目標角度 + **進度**（0 → 1），30 fps。
- **外面的程式（前處理 / 排程）**負責：拍照偵測方塊、選要夾哪一顆、選放到紅框哪一格、用 IK 算出手腕角度、判斷這一段做完了沒、再換下一顆。
- **示範來源**：這個 repo 上層（`pickcube/`）的 IK 規劃器（跟實機 `run_real.py` / `record_auto.py` 同一套）在模擬裡執行。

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

**只訓練不需要 MuJoCo**，有 lerobot 就可以。資料集已經在 repo 裡（`learning/data/`）。所有指令都在 `learning/` 資料夾裡執行。

### 安裝（RTX 50 系列要注意 PyTorch 版本）

RTX 5070 Ti 是 Blackwell（sm_120），**PyTorch 要用 CUDA 12.8 以上的版本**（`cu128`），舊版會出現
`no kernel image is available for execution on the device`。

```bash
git clone https://github.com/jun-long/so101_kinematics.git ~/so101_kinematics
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
cd ~/so101_kinematics/learning
bash scripts/train_pick.sh                                       # 100k 步、batch 64、lr 1e-5 → outputs/train/act_pick
STEPS=100000 BATCH=128 LR=1e-4 NAME=act_pick_lr1e-4 bash scripts/train_pick.sh   # 對照組
FK_LAMBDA=0.01 BATCH=128 LR=1e-4 NAME=act_pick_v7_fk0.01 bash scripts/train_pick.sh  # 加上夾取點 / 放置點 loss
```

| 變數 | 預設 | 說明 |
|---|---|---|
| `STEPS` | 100000 | 總步數 |
| `BATCH` | 64 | 5070 Ti（16 GB）放 128–256 都沒問題（模型很小，64 只用約 2.4 GB） |
| `LR` | 1e-5 | ACT 預設；輸入只有 14 個數字，1e-4 可能學得更快，建議兩個都跑比較 |
| `SAVE` | 5000 | 每幾步存一個 checkpoint，同時算一次驗證集 eval_loss |
| `NAME` | act_pick | 輸出 `outputs/train/<NAME>`，log `outputs/train_<NAME>.log` |
| `DATA` | data/sim_pick_v7 | 資料集 |
| `FK_LAMBDA` | 0 | 第二個 loss 的權重（見下面）；0 = 原本的 ACT loss，只記錄不訓練 |

- **第二個 loss（v7，`state_act/fk_loss.py`，`scripts/train_act_fk.py` = lerobot-train 加上它）**：ACT 原本的 loss 是正規化後關節角度的 L1，
  pan 差 1° 在哪裡都一樣，但夾取點在半徑 290 mm 會偏約 5 mm（v5 右側遠處偏 15–18 mm 就是 pan 差 3–6°）。第二個 loss 用運動學算夾爪的位置（mm）：
  - `grasp_mm`：目標夾取點在方塊附近（水平 20 mm 內、高度 40 mm 以下）的那幾格，預測和目標的夾取點距離；
  - `place_mm`：同樣算方塊（夾著的位置）在格位附近的那幾格。
  - loss = ACT loss + `FK_LAMBDA` ×（grasp_mm + place_mm）。兩個距離不管 λ 多少都會記錄：訓練 log 每 1000 步的 `grasp_mm` / `place_mm`，
    驗證集在 `step N: eval_loss` 前一行 `eval_parts: l1=... grasp_mm=... place_mm=...`。比較 λ = 0 和 λ > 0 要看這些，不要看 eval_loss（λ > 0 時它包含第二個 loss）。
  - checkpoint 還是一般的 ACT 模型，模擬驗證 / 實機程式不用改。

- 驗證集：最後 10% 的段落不拿來訓練，每 `SAVE` 步算一次 `eval_loss`（log 裡的 `step N: eval_loss=...`）。
- **一定要正規化 ENV**（腳本裡已經加了 `--policy.normalization_mapping`）：ACT 預設只正規化 VISUAL / STATE / ACTION，
  `environment_state` 會以原始 mm 數值（到 350）直接進模型，學不起來（v2 沒加的時候模擬成功率 22%，加了 59%）。
- 這台電腦（GTX 1080 Ti）batch 64 約 6 步/秒，100k 步約 4.8 小時。

> 手臂校正檔：`config/project.json` 的 `robot.calibration_file`（`~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`）這台電腦有就用它；沒有就改用 `config/calibration/my_awesome_follower_arm.json`（產生資料、IK 關節範圍用）。**這個副本不在 git 裡**，在沒校正過手臂的電腦上要自己從有校正的電腦複製過去。

## 2. 在模擬裡驗證（選最好的 checkpoint）

需要 MuJoCo；IK 規劃器 / 模擬場景直接用上層的 `pickcube/`（不用另外設定路徑）。
模型不在 git 裡（`learning/outputs/` 被忽略），訓練完把 `outputs/train/<NAME>` 和 log 自己複製回有模擬的電腦的 `learning/outputs/`：

```bash
python scripts/validate_checkpoints.py outputs/train/act_pick --log outputs/train_act_pick.log --trials 40
python scripts/make_cell_set.py --dataset sim_pick_v7       # 每格一顆的驗證組 -> data/cell_layouts_v7.json（只要做一次）
python scripts/validate_checkpoints.py outputs/train/act_pick --log outputs/train_act_pick.log --layouts data/cell_layouts_v7.json
```

- `--layouts`（v7 起建議用這個）：每個熱圖格子放一顆方塊、方塊角度取訓練資料角度之間最大空隙的中間（沒看過的角度），兩顆一組。
  輸出在 `validation_cell_layouts_v7/`。
- 每個 checkpoint 另外記錄 **夾取誤差**（夾爪開始合的那一格，實際關節 → 運動學夾取點 − 方塊位置，mm）和 **放置誤差**（方塊最後位置 − 給模型的格位，mm），
  平均 / p90 / 最大，畫在 `validation.png` 第三張圖；有 `eval_parts` 的訓練 log 也一起列出驗證集的 grasp_mm / place_mm。

- 每個 checkpoint 都跑**同一組** 40 個隨機配置（`--seed 2024`，1–2 顆方塊在任務區域內均勻隨機、隨機相機），用上面的完整流程。
- 最好的 = 放進紅框的方塊最多（同分比整段成功數，再比 eval_loss）。
- 輸出 `outputs/train/<NAME>/validation/summary.json`、`validation.png`。v3 另外記錄多做的段數（`extra_segments`）和逾時數。
- v3 模型會自動用 `eval_pick_policy.py`（看 `environment_state` 是 8 維），v2 模型用 `eval_sim_policy.py`。

單一模型（`--seed 2024` 的前 40 組 = 上面 validate 用的同一組配置）：

```bash
M=outputs/train/act_pick/checkpoints/050000/pretrained_model
python scripts/eval_pick_policy.py $M --trials 40 --seed 2024                                # 只看結果
python scripts/eval_pick_policy.py $M --trials 10 --seed 2024 --video --out outputs/eval_pick/demo   # 存影片 trial_XXX.mp4
python scripts/eval_pick_policy.py $M --trials 10 --seed 2024 --view                         # 即時 MuJoCo 視窗
python scripts/eval_pick_policy.py $M --start 7 --trials 8 --seed 2024 --view                # 只跑第 7 組
```

| 參數 | 說明 |
|---|---|
| `--trials` / `--seed` | 跑幾組、哪一組隨機配置（同一個 seed = 同樣的配置和相機） |
| `--start N` | 從第 N 組開始（前面的配置只跳過，不會改變後面的配置） |
| `--video` | 每組存一支影片（左：側面，右：機器人相機），mp4v 格式，VLC 可以播 |
| `--view` | 即時 MuJoCo 視窗（真實速度，需要螢幕），終端機同時印出每一段的目標、偵測誤差、怎麼結束、有沒有放好 |
| `--layouts <json>` | 用固定的配置檔代替隨機配置（例如下面的困難測試集），`--trials 0` = 全部 |
| `--segment-seconds` | 一段的逾時（預設 20 秒） |
| `--max-segments` | 一個配置最多做幾段（預設 4，含重夾） |

輸出的 `summary.json` 每組都有：方塊真實位置、最後位置、每一段的偵測目標、偵測誤差、結束方式（`done` / `timeout`）、
進度最大值、有沒有放好。

用 IK 規劃器本身當「策略」跑同一個流程（同樣的進度判斷結束）：測試的 8 組全部成功、每段都正常結束、沒有多夾。

### 困難測試集（老師失敗過的配置）

產生資料時，IK 規劃器有 175 次夾取沒把方塊放進紅框，來自 121 個配置（213 顆方塊）。`make_hard_set.py` 把這 121 個配置
原樣保留（同樣的方塊、角度、相機），存成 `data/hard_layouts_v3.json`，用來測模型在困難情況的表現：

```bash
python scripts/make_hard_set.py                     # 從 data/sim_pick_v3_gen_log.jsonl 重建（已經在 repo 裡）
python scripts/eval_pick_policy.py $M --layouts data/hard_layouts_v3.json --trials 0 --out outputs/eval_pick/hard
```

老師在這 121 個配置的成績（含重夾，最多 4 次）：全部放好 58/121、方塊 139/213。這些失敗大多是偵測誤差大（中位數 11 mm）。

### 分佈圖

```bash
python scripts/plot_splits.py     # 訓練 / 驗證集（最後 10%）/ 40 個模擬驗證配置 → outputs/sim_pick_v3_splits.png
```

### 目前的結果（v3，RTX 5070 Ti 訓練：batch 128、lr 1e-4）

| 模型 | 標準 40 組：整段成功 | 標準 40 組：放進紅框 | 困難 121 組：整段成功 | 困難 121 組：放進紅框 |
|---|---|---|---|---|
| v2n 90k（舊版最好） | 23 / 40 | 32 / 54 | — | — |
| 老師（IK 規劃器） | — | — | 58 / 121 | 139 / 213 |
| **v3 050000** | **40 / 40** | **54 / 54** | **76 / 121** | **156 / 213** |
| v3 085000 | 39 / 40 | 53 / 54 | 60 / 121 | 141 / 213 |

- 一般情況兩個都接近老師的水準；困難情況 050000 明顯比較穩，所以目前用 **050000**。
- 85k 的 eval_loss 不一定比較差，但困難情況表現變差：選模型要看模擬成功率，不要只看 eval_loss。
- 標準 40 組裡唯一失敗的（85k 第 7 組）：方塊在手臂正前方 (121, 23)，夾空後被推進盲區，之後偵測不到。
- 困難測試集上 ACT 放好的比老師多（只有 ACT 成功 30 個配置，只有老師成功 12 個）：ACT 的動作接近上萬段示範的平均，
  偵測有中等誤差時反而比較容易夾到。這是推測，還沒驗證；而且這個測試集是挑「老師失敗過」的，老師的成績本來就偏低。

## 3. 重新產生資料

```bash
python scripts/gen_pick_dataset.py --dry-run                          # 只算配置數
python scripts/gen_pick_dataset.py --rounds 16 --workers 10           # 約 7,300 個配置 → data/sim_pick_v4
python scripts/gen_pick_dataset.py --rounds 16 --workers 10 --resume  # 中斷後接續
python scripts/plot_dataset.py --root data/sim_pick_v4                # 方塊分佈圖 → outputs/sim_pick_v4_heatmap.png
```

**每份資料都附上產生它的設定**，資料和 `project.json` 一對一：
- `data/<名稱>_project.json`：產生時的 `config/project.json`（或 `--config`）的副本，第一次執行時寫入，`--resume` 會沿用。
- `data/<名稱>_calibration.json`：產生時的手臂校正檔（或 `--calibration`），**不在 git 裡**。
- `eval_pick_policy.py`、`validate_checkpoints.py` 會從模型的 `train_config.json` 找到它的資料，自動用那份設定跑模擬；
  `plot_dataset.py`、`plot_splits.py` 也是。要指定別的設定：`SO101_CONFIG=data/<名稱>_project.json python scripts/...`。
- `run_real_policy.py` 用的是現在的 `config/project.json`（實機），如果跟模型資料的設定不同，開頭會列出差異。

| 參數 | 預設 | 說明 |
|---|---|---|
| `--root` | `data/sim_pick_v4` | 輸出的資料夾（已存在就要 `--resume` 或換名字，不會覆蓋） |
| `--config` | `config/project.json` | 用哪份設定產生 |
| `--calibration` | 設定裡的 `robot.calibration_file` | 用哪個手臂校正檔（模擬的夾爪範圍、關節限制） |
| `--rounds` | 16 | 跑幾輪（每輪 117 格 × 4 個 yaw 區間） |
| `--seed` | 3 | 配置的亂數種子（v2 用 0，所以位置不會重複） |
| `--p-two` | 0.5 | 加第 2 顆的機率 |
| `--workers` | 8 | 平行的模擬數 |
| `--limit` | — | 只跑前 N 個配置（測試用） |

## 4. 實機測試（`scripts/run_real_policy.py`）

需要的環境（**不需要 MuJoCo**）：lerobot（含 feetech 馬達驅動：`pip install -e "~/lerobot[feetech]"`）、PyTorch、
opencv-python、scipy、matplotlib；手臂校正檔（`~/.cache/...` 或 `config/calibration/`）。

外層程式跟 `eval_pick_policy.py` 一樣，相機 / 手臂 / 安全設定直接用上層的 `scripts/run_real.py`；
預設值（port、相機、速度、要不要確認）都來自 `config/project.json` 的 `real_run`。在 `learning/` 裡執行：

```bash
M=outputs/train/act_pick_b128_lr1e-4/checkpoints/050000/pretrained_model
# 0) 不接手臂、不接相機：用存好的照片跑偵測 + 輸入 + 模型算一次
python scripts/run_real_policy.py $M --image ../data/real_frames/ep040_f0000.png
# 1) 接相機、不動手臂
python scripts/run_real_policy.py $M --camera 0 --dry-run
# 2) 實機：半速，每顆先問，進度到 0.15（方塊正上方）會停下來問對準了沒
python scripts/run_real_policy.py $M --port /dev/ttyACM0 --camera 0
# 3) 確定沒問題後
python scripts/run_real_policy.py $M --speed 1.0 --yes
```

- 每段：回休息姿勢 → 拍照 → 選最近的方塊和空格 → IK 規劃器只用來算手腕角度（`grasp_roll` / `place_roll`）→ 模型每一幀讀 6 個馬達角度、輸出指令。
- **進度只在手臂離開休息姿勢（> 3°）之後才算**：在休息姿勢時，開始和結束看起來一樣，模型在那裡會輸出進度 ≈ 1。
  離開後進度從 0 開始往上，到 0.9 以上且回到休息姿勢 0.5 秒 = 這段做完。
- 安全：每個指令都夾在校正檔的關節範圍內，再加 lerobot 的 `--max-rel-deg`（預設 10°）；進度過 0.40（夾完抬起）時讀夾爪，
  < `gripper_holding_min` 代表沒夾到 → 停止這段、回休息；Ctrl+C 停住，按 Enter 慢慢回休息；結束時關扭力（`--keep-torque` 保持）。
- 紅框：每張照片都從遠側邊（靠相機那側，不會被已放好的方塊擋住）+ 外框尺寸（`--zone-outer-mm`，約 105 x 55）重建整個紅框；
  找不到遠側邊時用最後一次成功的位置（`outputs/real_policy/red_zone.json`，`--reset-red-zone` 清掉），再沒有就用設定的位置（`place.center_marker_mm`）。
- 方塊角度：用頂面的兩條後側邊線（次像素）算，位置用新角度重新對位（`--cube-fit iou` = 原本的輪廓比對）。跟 `../scripts/run_real.py` 共用同一套函式。
- `--speed 0.5` = 每一幀的間隔變兩倍（模型照樣一幀一幀輸出，只是送得比較慢）；`--segment-seconds` 是全速的秒數。
- 輸出 `outputs/real_policy/<時間>/`：每段的照片、疊圖（綠線 = IK 規劃器會怎麼夾，用來對照模型）、
  `seg<N>_traj.json`（每一幀的角度 / 指令 / 進度）、`log.json`、`run.mp4`。
- 只在模擬資料上訓練過：第一次一定半速、手放在旁邊；實機的 offset、相機、夾爪都可能跟模擬不一樣。

## 程式

| 檔案 | 用途 |
|---|---|
| `state_act/pick.py` | v3：environment_state 編碼、進度標記、外面的程式選方塊 / 格子、錄製每一次夾取 |
| `state_act/sim.py` | MuJoCo 場景（so101_kinematics）、任務區域、取樣、v2 錄製 |
| `state_act/common.py` | 共用設定、v2 的 environment_state 編碼 |
| `scripts/gen_pick_dataset.py` | 產生 v3 資料集 |
| `scripts/train_pick.sh` | 訓練 v3 |
| `scripts/run_real_policy.py` | v3 實機：相機 + lerobot 手臂，模型開手臂，外層程式同上 |
| `scripts/eval_pick_policy.py` | v3 模擬評估（完整流程 + 進度判斷結束），可存影片、即時視窗、固定配置 |
| `scripts/make_hard_set.py` | 從產生紀錄挑出老師失敗過的配置 → `data/hard_layouts_v3.json`（困難測試集） |
| `scripts/plot_splits.py` | 訓練 / 驗證集 / 模擬驗證配置的分佈圖 |
| `scripts/validate_checkpoints.py` | 每個 checkpoint 模擬驗證，選最好的 |
| `scripts/plot_dataset.py` | 資料集方塊分佈圖 |
| `scripts/gen_sim_dataset.py`, `eval_sim_policy.py`, `viz_episodes.py` | v1 / v2（整段只給第一幀座標） |

## 資料集

| 資料集 | 段數 | 說明 |
|---|---|---|
| `data/sim_pick_v7` | 10,231（4,614,927 幀，約 42.7 小時；93 次沒放好不存） | **v7**：同 v6，加上：夾爪動作獨立一步（手臂停住等夾爪真的停下來，模擬夾爪每秒 35–65 刻度、指令夾在目前位置 ±10，跟實機一樣慢）；空夾改在回休息姿勢途中（`place.close_empty_at 0.5`）；模擬方塊偵測用頂面邊線法（跟實機 run_real 一樣）；休息姿勢的手臂下方不生成方塊。設定在 `data/sim_pick_v7_project.json`（`sim` 區段）。驗證組 `data/cell_layouts_v7.json`（111 顆、56 次） |
| `data/sim_pick_v6` | 10,106（3,726,009 幀，約 34.5 小時；206 次沒放好不存） | **v6**：同 v5，紅框位置照 12-10 實機照片重新量（`center_marker_mm [201.3,383.8]`）、`first_slot_shift_mm 0`、放下時夾爪固定 -95°（`release_pitch_deg`）；只存方塊**整顆**在紅框內的段落（v5 以前看中心）。設定在 `data/sim_pick_v6_project.json` |
| `data/sim_pick_v5` | 10,271（3,896,143 幀，約 36 小時；121 次沒放好不存） | **v5**：同 v4，`grasp_offset_tip_mm [-27.5,-1.4]`（-20 夾爪尖會戳到方塊、-35 會推歪）。設定在 `data/sim_pick_v5_project.json` |
| `data/sim_pick_v4` | 10,243（3,888,674 幀，約 36 小時；235 次沒夾到不存） | **v4**：同 v3 的格式，設定換成新夾爪（`grasp_offset_tip_mm [-20,-1.4]`、`gripper_open 95`、夾爪校正）、放開慢（`release_s 1.5`、`release_open 40`、`release_z 7`）、紅框數方塊選格位（`slot_mode count`）。設定在 `data/sim_pick_v4_project.json` |
| `data/sim_pick_v3` | 10,221（3,603,686 幀，約 33 小時） | **v3**：一段 = 一次夾取（設定 `data/sim_pick_v3_project.json` = 舊夾爪），輸入 = 目標方塊 + IK 手腕角度 + 格子，輸出含進度 |
| `data/sim_state_act_v2` | 3,344 | v2：一段 = 整個配置（1–2 顆），輸入 = 第一幀兩顆方塊座標 |
| `data/sim_state_act` | 367 | v1：格點 × 固定 4 個 yaw |

v2 的結果（同一組 40 個配置）：最好的 checkpoint 放進 32/54 顆。主要問題是放完還會一直夾、第二顆分不清、手腕角度學成中間值，
所以改成 v3。

## 注意

- 準確度主要受限於座標偵測：偵測誤差 10 mm 以上時，ACT 和老師都常常失敗（ACT 只能照偵測到的座標去做）。
- 手臂正前方（x ≈ 100–130 mm、y 在 ±60 mm 內）停靠時夾爪會擋住相機：產生資料時這裡約 44% 的方塊一直沒被偵測到，
  資料也比較少。要改善得改拍照姿勢或偵測，改完要重新產生資料。
- 模擬參數用 so101_kinematics 的 `config/project.json`；實機部署前要用實機的 offset。
- 實機部署：`scripts/run_real_policy.py`（第 4 節），還沒在實機上測過。
