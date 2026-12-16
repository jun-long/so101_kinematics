# SO-101 夾方塊：實機執行手冊

> 所有可調參數都在 **`config/project.json`**，不用改任何 `.py`。
> 指令的參數（例如 `--speed 1.0`）只影響那一次執行，會暫時蓋過設定檔的值。

---

## 0. 每次開始前

```bash
conda activate lerobot
cd ~/lerobot_new
```

| 檢查 | 指令 | 說明 |
|---|---|---|
| 手臂的 USB port | `lerobot-find-port` | 預設 `/dev/ttyACM0`，不同就改 `real_run.port` |
| 相機編號 | `lerobot-find-cameras opencv` | 預設 `0`，不同就改 `real_run.camera` |
| 校正檔存在 | `ls ~/.cache/huggingface/lerobot/calibration/robots/so_follower/` | 要有 `my_awesome_follower_arm.json` |
| 4 個 marker、紅框位置沒動 | 用眼睛看 | 動過就要重新量 `markers.layout_mm`、`markers.pan_axis_in_marker_mm` |
| 手臂在休息姿勢 | 用眼睛看 | 程式一開始會慢慢移到休息姿勢 |

---

## 1. 執行步驟（第一次請依序做）

### 步驟 1：用照片乾跑（不接手臂、不接相機）

確認程式和設定檔沒問題。

```bash
python scripts/run_real.py --image data/real_frames/ep040_f0000.png
```

### 步驟 2：只接相機，手臂不動

確認相機畫面、marker、方塊偵測都正常。

```bash
python scripts/run_real.py --dry-run
```

打開 `outputs/real_run/<時間>/pick1_overlay.png` 檢查：
- 4 個 marker 有綠框
- 紅框有紫色框
- 方塊有標座標
- 綠線（規劃好的手臂姿勢）末端的圈落在要夾的方塊上

### 步驟 3：實機，半速，每一步都問

第一次實機請把手放在手臂旁邊。

```bash
python scripts/run_real.py
```

### 步驟 4：確認沒問題後，全速、不問

```bash
python scripts/run_real.py --speed 1.0 --yes
```

### 常用的單次參數

| 參數 | 作用 |
|---|---|
| `--speed 0.3` | 這次用 0.3 倍速 |
| `--max-picks 1` | 只夾一顆就停 |
| `--no-hover-check` | 不停在方塊上方確認 |
| `--yes` | 完全不問（不確認、不懸停） |
| `--keep-torque` | 結束時不關扭力（手臂不會軟掉） |
| `--method homography` | 換成另一種畫面與桌面的對應方式（預設 `selfcal`） |
| `--port /dev/ttyACM1 --camera 2` | 換 port 或換相機 |

---

## 2. 執行中會問的問題

| 提示 | 按鍵 |
|---|---|
| `Arm will move to the rest pose` | Enter = 開始，q = 離開 |
| `Enter = pick, s = skip this cube, q = quit` | 夾這顆／跳過這顆／結束。按之前可以先看 `pickN_overlay.png` |
| `above the cube: aligned?` | 手臂停在方塊上方 70 mm。對準了按 Enter 往下夾；沒對準按 a 回休息姿勢（記下偏差，見第 4 節） |
| 任何時候按 **Ctrl+C** | 手臂停在原地；接著 Enter = 慢慢回休息姿勢，q = 留在原地 |

會自動處理的狀況：
- **夾爪合上後讀值 < `robot.gripper_holding_min`**：判斷為沒夾到，抬起來回休息姿勢，不搬去紅框，下一輪重新拍照。
- **紅框兩格都有方塊**：停止，不疊放。
- **畫面裡沒有方塊了**：結束。

⚠ **程式結束時會關扭力（手臂會軟掉）**。正常結束時手臂會在休息姿勢；如果中途停在半空中，結束前要扶住手臂，或用 `--keep-torque`。

---

## 3. 輸出

每次執行都會在 `outputs/real_run/<日期_時間>/` 留下：

| 檔案 | 內容 |
|---|---|
| `pickN_photo.png` | 第 N 次拍的照片 |
| `pickN_overlay.png` | 偵測結果加上規劃路徑（綠線 = 夾取瞬間的手臂姿勢，藍線 = 夾取點的移動路徑） |
| `pickN_traj.json` | `frames` = 規劃的每一格關節角度；手臂有動時多 `ticks` = 實際送出的每一個指令 `cmd` 和緊接著讀回來的關節角度 `q`（含夾爪等待），加上方塊位置。比對實際夾取點：`cd learning && python scripts/ik_grasp_error.py ../outputs/real_run/<時間>`（ACT 的 `outputs/real_policy/<時間>` 也可以） |
| `run.mp4` | 整段執行的相機錄影（30 fps，手臂動作過程也有），接相機時自動錄；`real_run.record_video: false` 或加 `--no-video` 關閉。用 `--image` 時不會錄 |
| `log.json` | 每一次夾取的紀錄：方塊座標、格位、紅框裡看到的方塊 `cubes_in_zone`（`slot_mode: count`；`dark` 時是各格的黑色比例 `slots_dark`）、夾爪讀值 `gripper_after_close`、是否沒夾到或中途放棄 |

---

## 4. 現象 → 改 `config/project.json` 哪個欄位

座標方向（base frame，單位 mm）：**+x = 往前（遠離手臂），+y = 手臂的左邊**，z 往上。

### 位置偏差（最常調的）

| 現象 | 改哪裡 | 怎麼改 |
|---|---|---|
| 懸停時夾爪**每次都偏同一個方向、同樣距離** | `correction.cube_xy_offset_mm` | 夾爪停在方塊**前面（靠手臂）** 5 mm → 填 `[5, 0]`；夾爪停在方塊**左邊** 3 mm → 填 `[0, -3]`（方向是「方塊相對夾爪」的偏差） |
| 偏差**越遠越大**、偏在旋轉方向（左右） | `markers.base_yaw_deg` | 每 0.5° 在 30 cm 處約差 2.6 mm。⚠ 這也是 pan 的零點，重新校正 lerobot 後要重新擬合 |
| 偏差在**整個工作區都一樣**，而且是量測問題 | `markers.pan_axis_in_marker_mm` | 手臂轉軸在 marker 座標的位置（原點 = ID3 靠手臂那側的角，x = 遠離手臂，y = 手臂左邊） |
| 放進紅框的方塊**總是偏向同一側** | `correction.place_xy_offset_mm` | 方塊總是落在格位**往左** 4 mm → 填 `[0, -4]` |
| 放下的方塊位置偏 1 cm 左右，而且跟夾爪方向有關 | `robot.held_offset_tip_mm` | 目前 `[-13, -3]` 是模擬量的；錄製資料擬合的是 `[-22.1, -11.3]`（還沒採用） |
| 夾取點在夾爪裡太深或太淺 | `robot.grasp_offset_tip_mm` | 方塊中心相對夾爪尖端的位置。原本 `[-35, -4.4]`（錄製資料擬合），換新夾爪後實機調成 `[-20, -1.4]`。**換夾爪就要重新確認** |

### 高度、動作

| 現象 | 改哪裡 |
|---|---|
| 夾的時候指尖碰到桌面／夾得太高 | `motion.grasp_z_mm`（目前 -2） |
| 往下時撞到旁邊的方塊 | `motion.pre_grasp_z_mm`、`motion.hover_z_mm` |
| 放開的高度 | `place.release_z_mm`（目前 7） |
| 放開時方塊被往活動夾爪那邊**彈出去** | `place.release_s` 調大（放開花幾秒，目前 1.5；原本 0.6）、`place.release_open` 調小（放開時只開到多少，目前 40；要比夾住時的讀值 ~15 大） |
| 夾太緊（放開時有反彈）／夾太鬆（搬運時滑掉） | `real_run.gripper_max_rel`（夾爪指令最多比實際位置多擠多少，目前 5；原本 10 = 跟其他關節一樣） |
| 搬運時太低、勾到東西 | `motion.lift_z_mm` |
| 整體太快或太慢 | `real_run.speed`（或指令加 `--speed`） |
| 休息姿勢不對（拍照時手臂擋住畫面） | `robot.rest_q` |
| 夾爪開合的範圍 | `robot.gripper_open`（夾之前張開多少，目前 95）／`robot.gripper_closed` |
| 明明夾到了卻判斷沒夾到（或相反） | `robot.gripper_holding_min`（空夾約 1.4，夾住約 15；看 `log.json` 的 `gripper_after_close`） |

### 偵測

| 現象 | 改哪裡 |
|---|---|
| 方塊偵測不到（光線暗、方塊反光） | `cube.max_gray` 調大（目前 90） |
| 陰影或桌上的黑色東西被當成方塊 | `cube.max_gray` 調小；`cube.min_area_ratio`／`max_area_ratio`／`min_fill` 調嚴 |
| 夾爪旁邊的方塊被遮掉、偵測不到 | `vision.robot_mask_tip_radius_mm` 調小（目前 25） |
| 手臂的黑色馬達被當成方塊 | `vision.robot_mask_radius_mm`／`robot_mask_tip_radius_mm` 調大 |
| 紅框偵測不到（log 顯示 `red zone NOT seen`） | 確認 `place.center_marker_mm`；或把 `vision.red_zone_max_dist_mm` 調大 |
| 放下的方塊歪斜、角超出紅框 | `place.align_to_zone` 設 `true`（預設；放下前轉手腕讓方塊邊與紅框平行） |
| 放哪一格怎麼決定 | `place.slot_mode`：`count`（目前）= 數紅框裡的方塊，0 顆放靠手臂那格，1 顆放離它遠的那格（太近就再往紅框邊推），2 顆 = 滿；`dark` = 舊方法（每格的黑色比例） |
| 第一顆放的位置 | `place.first_slot_shift_mm`（目前 10；第一格往紅框靠手臂的邊移） |
| 第二顆放的位置要調 | `place.second_slot_shift_mm`（正 = 往紅框遠邊，負 = 往中間；`count` 時第一顆放偏會自動再推開） |
| 第二顆離第一顆太近／太遠 | `place.slot_min_gap_mm`（`count`：至少隔 方塊 + 0.6 × 這個值） |
| （`dark` 時）空的格位被當成「已有方塊」／相反 | `place.slot_max_dark` 調大／調小（目前 0.06；看 `log.json` 的 `slots_dark`） |
| 紅框只想放 1 顆，或想放更多顆 | `place.slot_min_gap_mm`、`place.slot_margin_mm`、`place.size_mm` |
| `marker reprojection > 3 px` 的警告 | marker 的量測值（`markers.layout_mm`、`markers.size_mm`）可能有錯，或有 marker 被翹起來 |

---

## 5. 檢查工具（不會動手臂）

| 指令 | 用途 |
|---|---|
| `python scripts/run_on_image.py <照片>` | 單張照片的偵測與規劃結果 |
| `python scripts/compare_dataset.py` | 目前設定跟 86 筆錄製資料的夾取位置比對 |
| `python scripts/compare_endpoints.py` | 錄製和規劃的末端點（FK）比對，包括放置 |
| `python scripts/overlay_sim_real.py <照片>` | 模擬手臂疊到真實照片上，檢查手臂和 marker 的相對位置 |
| `python scripts/read_joints.py` | 讀關節角度（⚠ 會關扭力，要先扶住手臂） |
| `python scripts/mj_run.py --view --camera basic` | MuJoCo 模擬（改了設定檔之後，可以先在模擬跑一次） |
| `python scripts/mj_check_base.py` | 檢查模擬底座和運動學是否一致 |

---

## 6. 自動錄製 ACT／VLA 資料集

程式負責算逆運動學並控制手臂（取代 leader 手臂遙控），錄成和 `pick_place_P0_backup86` **完全相同格式**的 LeRobot 資料集：
- 30 fps
- `observation.state`（6 個關節）
- `observation.images.front`（640×480）
- `action`（6 個關節目標）
- 相同的任務文字

兩份資料可以合併訓練。

設定在 `config/project.json` 的 `record` 區塊：資料集名稱、段數、任務文字、速度。port、相機、安全設定沿用 `real_run`。

### 指令

```bash
# 先在沒有硬體的情況下測一次（假手臂 + 一張照片，存到暫存資料夾）
python scripts/record_auto.py --fake data/real_frames/ep040_f0000.png --root /tmp/test_ds --num-episodes 1

# 實際錄製（照 config 的 record 設定）
python scripts/record_auto.py

# 指定名稱與段數
python scripts/record_auto.py --repo-id group1/pick_place_auto --num-episodes 20

# 接著同一份資料集繼續錄
python scripts/record_auto.py --resume

# 前幾段想確認時：每顆停在方塊上方問一次（停住的時間不會錄進去）
python scripts/record_auto.py --hover-check
```

### 每一段的流程

1. 程式問 `put the cubes, hands away. Enter = record`：把方塊隨意放好，手離開畫面，按 Enter。
2. **開始錄**：
   - 休息姿勢靜止 0.5 秒（`record.settle_s`）
   - 拍照 → 規劃 → 夾 → 放 → 再拍照……直到沒有方塊或紅框滿了
   - 回到休息姿勢，再靜止 0.5 秒
3. **停止錄**，程式問 `Enter = save, r = discard (redo), q = save and stop`。
4. 把紅框裡的方塊拿出來重新擺，回到第 1 步。

- **沒夾到**：會照實錄下「抬起 → 回休息姿勢 → 重新拍照 → 再夾一次」。這也是有用的恢復動作資料；不想要的話，該段結束時按 r 丟掉。
- **拍照和規劃時**：手臂是靜止的，這段時間不寫入任何影格，所以資料裡不會有卡住不動的片段。
- **Ctrl+C**：目前這段丟掉，已存的不受影響，資料集會正常關閉。

### 存在哪、怎麼用

- 位置：`~/.cache/huggingface/lerobot/<repo_id>/`（或 `--root` 指定的資料夾）。**不會上傳到 Hugging Face。**
- 看錄好的資料：
  ```bash
  lerobot-dataset-viz --repo-id group1/pick_place_auto --episode-index 0
  ```
- 訓練 ACT：和原本 86 段的資料集一樣，`lerobot-train --dataset.repo_id=group1/pick_place_auto --policy.type=act ...`
- 和 86 段資料合併（lerobot 內建工具，這裡還沒實際試過）：
  ```bash
  lerobot-edit-dataset --new_repo_id group1/pick_place_merged --operation.type merge \
    --operation.repo_ids "['group1/pick_place_P0_backup86', 'group1/pick_place_auto']"
  ```

### 錄製前建議

- 先用 `run_real.py` 實機跑幾次，確認夾得準、放得準，再開始錄。錄進去的偏差會被 ACT 學起來。
- 方塊位置、角度盡量多樣，包括靠近手臂、遠處、不同角度。
- 程式錄的動作很「規律」（每次都是同樣的路徑形狀），和人手遙控的資料不同；兩種混合訓練通常比較穩。
