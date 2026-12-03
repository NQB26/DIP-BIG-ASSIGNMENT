# DIP-BIG-ASSIGNMENT — Hệ thống giám sát an toàn phòng thí nghiệm

Bài tập lớn môn Xử lý ảnh số (Digital Image Processing). Hệ thống phân tích video hoặc camera USB, phát hiện người và vật thể, theo dõi ID người, kiểm tra các quy tắc an toàn và hiển thị cảnh báo trên Dashboard cục bộ.

Repository: <https://github.com/NQB26/DIP-BIG-ASSIGNMENT>

## 1. Chức năng và kiến trúc

| Quy tắc | Nội dung | Vùng | Thời gian xác nhận trong profile Dashboard All |
|---|---|---|---:|
| R1 — `NO_LAB_COAT` | Phát hiện người không mặc áo blouse (ghép áo với người bằng IoA) | `general` | 2,5 s |
| R2 — `RESTRICTED_ZONE` | Điểm giữa cạnh dưới bbox người nằm trong polygon hạn chế | `restricted` | 1,5 s |
| R3 — `PHONE_USAGE` | Phát hiện ứng viên hành vi sử dụng điện thoại dựa trên liên kết điện thoại với cổ tay bằng pose | `general` | 3,0 s |

Các ngưỡng được cấu hình bằng YAML. R3 chỉ là dấu hiệu nghi sử dụng điện thoại, không khẳng định chắc chắn hành vi. Bộ lọc thời gian FSM (NORMAL → PENDING → CONFIRMED → COOLDOWN) hạn chế cảnh báo chớp tắt và trùng lặp. ByteTrack chỉ theo dõi lớp `person`; áo và điện thoại được liên kết theo từng frame.

```mermaid
flowchart LR
    A[Video hoặc camera] --> B[YOLO Detection]
    B --> M[Detection fusion - optional Pose Assist]
    A --> P[YOLO Pose khi cần R3 hoặc Pose Assist]
    P --> M
    M --> C[ByteTrack]
    M --> D[Rule Engine R1 R2 R3]
    C --> D
    P --> D
    Z[Zones và Rules YAML] --> D
    D --> F[FSM]
    F --> E[Event log và minh chứng]
    E --> W[Dashboard]
    W -->|Chọn nguồn và chạy/dừng| A
```

Dashboard hỗ trợ tải video, chọn camera, vẽ vùng polygon, lựa chọn rule/CPU/GPU, xem ảnh đã xử lý và tracking ID, xem lịch sử cảnh báo, minh chứng và xuất CSV. Server HTTP dùng thư viện chuẩn Python; không cần Node.js, Flask hoặc cơ sở dữ liệu bên ngoài.

## 2. Cấu trúc thư mục

```text
DIP-BIG-ASSIGNMENT/
├── configs/              # Cấu hình rule, vùng, dataset
├── data/                 # Đặt video kiểm thử và ground truth
├── models/               # Đặt model áo blouse đã train
├── events/               # JSON schema và tài liệu sự kiện
├── reports/              # Kết quả phân tích dữ liệu, tài liệu kỹ thuật cũ
├── scripts/              # Chuẩn bị dữ liệu, train, kiểm thử và script chạy
├── src/
│   ├── perception/       # YOLO detection và pose
│   ├── tracking_rules/   # ByteTrack, hình học, liên kết đối tượng, FSM
│   ├── pipeline/         # Pipeline tích hợp, overlay, log, minh chứng
│   ├── dashboard/        # HTTP API, giao diện web, zone editor
│   └── evaluation/       # Đánh giá cảnh báo
├── tests/                # Bộ kiểm thử tự động
├── runs/                 # Tự sinh khi chạy (không cần có sẵn)
├── best.pt               # Checkpoint hand pose cũ, KHÔNG phải model áo blouse
├── yolo11n-pose.pt        # Checkpoint pose người
├── pytest.ini
├── requirements.txt
└── README.md
```

## 3. Cài đặt môi trường

### 3.1. Yêu cầu

- Windows 10/11 64-bit; hướng dẫn bên dưới dùng PowerShell. Python 3.12 64-bit được khuyến nghị. Linux/macOS có thể chạy bằng Python và OpenCV tương thích, nhưng chưa xác nhận toàn bộ quy trình trên các hệ điều hành này.
- Git (nếu clone repository), trình duyệt Edge/Chrome, Internet khi tải thư viện hoặc model lần đầu.
- CPU dùng được; GPU NVIDIA và driver phù hợp là tùy chọn. Camera USB chỉ cần khi chạy trực tiếp. FFmpeg trong PATH là tùy chọn để chuyển codec clip minh chứng sang H.264.

### 3.2. Tải project

Nếu dùng Git:

```powershell
git clone https://github.com/NQB26/DIP-BIG-ASSIGNMENT.git
cd DIP-BIG-ASSIGNMENT
```

Nếu dùng ZIP bản wrap-up, giải nén rồi mở PowerShell ở thư mục chứa `README.md`, `requirements.txt` và `src/`. Dùng bản mã nguồn đã tích hợp Dashboard/Zone Editor; clone nhánh chưa cập nhật có thể chưa chứa các tính năng này.

### 3.3. Tạo môi trường ảo

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
```

Nếu không có Python Launcher `py`, dùng `python -m venv .venv` sau khi xác nhận `python --version` là 3.12. Nếu PowerShell chặn Activate.ps1, có thể dùng trực tiếp `.\.venv\Scripts\python.exe` thay cho `python` trong mọi lệnh bên dưới (không cần thay đổi execution policy). Nếu đã có `.venv` hoạt động, chỉ cần kích hoạt lại.

### 3.4. Cài thư viện

**Cách mặc định (khuyến nghị để bắt đầu): cài PyTorch CPU, sau đó cài requirements.**

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

**Nếu sử dụng GPU NVIDIA:** chọn Windows / Pip / Python / phiên bản CUDA phù hợp tại <https://pytorch.org/get-started/locally/>, chạy lệnh cài PyTorch tương ứng thay cho lệnh CPU ở trên, rồi chạy `python -m pip install -r requirements.txt`. Không cài đè bản CPU nếu GPU đang hoạt động. PyTorch và TorchVision phải là cặp tương thích. File requirements giữ phiên bản gốc của `ultralytics`, `trackers`, `supervision`, còn PyTorch/TorchVision dùng khoảng phiên bản để pip chọn cặp phù hợp; đây không phải lockfile của toàn bộ môi trường.

Kiểm tra thư viện:

```powershell
python -c "import cv2, numpy, torch, torchvision, ultralytics, supervision, yaml, pytest, jsonschema; from trackers import ByteTrackTracker; print('Imports OK'); print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Kiểm tra khởi tạo wrapper ByteTrack thực tế (không cần video):

```powershell
$env:PYTHONPATH = "$PWD\src"
python -c "from tracking_rules.tracker import PersonTracker; t=PersonTracker(); print('ByteTrack OK:', t.update([]))"
```

Nếu CUDA là `False`, chọn CPU. Không cần CUDA Toolkit chỉ để chạy PyTorch wheel CPU. Có thể lưu phiên bản đã cài thực tế để tái lập môi trường sau khi demo thành công bằng `python -m pip freeze | Set-Content -Encoding utf8 requirements-lock.txt` (file bổ sung, không thay thế requirements chính).

## 4. Chuẩn bị model và video

| File | Tình trạng trong ZIP wrap-up | Sử dụng |
|---|---|---|
| `yolo11n.pt` | Chưa có; Ultralytics có thể tự tải khi chạy lần đầu | COCO person/cell phone; cần cho mọi chế độ |
| `models/labcoat_best.pt` | Chưa có; chép checkpoint áo blouse đã train của nhóm | R1 hoặc All |
| `yolo11n-pose.pt` | Có sẵn | R3 và Pose Assist |
| `best.pt` | Có sẵn nhưng metadata ghi task `pose`, lớp `hand` | Không dùng cho R1; giữ lại checkpoint cũ |
| `data/zone_test.mp4` | Chưa có; đặt video của nhóm vào đây hoặc tải từ Dashboard | Ví dụ demo video |

Nếu checkpoint áo blouse đang ở `runs/detect/runs/detect/labcoat_v3_baseline/weights/best.pt`, Dashboard ưu tiên đường dẫn đó nếu tồn tại. Bạn có thể chép file đó vào `models/labcoat_best.pt` hoặc nhập đường dẫn đúng trong cấu hình nâng cao. Model áo blouse phải là object detection với lớp `lab_coat` (hoặc `labcoat`); không được dùng model hand/pose làm model áo. Chỉ dùng checkpoint tin cậy của nhóm hoặc nguồn chính thức.

Tải trước model COCO (khi có Internet):

```powershell
python -c "from ultralytics import YOLO; m=YOLO('yolo11n.pt'); print(m.names)"
```

Kiểm tra model áo đã chép:

```powershell
python -c "from ultralytics import YOLO; m=YOLO('models/labcoat_best.pt'); print(m.task, m.names)"
```

Kết quả cần có task `detect` và lớp áo blouse phù hợp. Nếu chưa có model áo, **chạy Tracking, R2 hoặc R3 thay vì All/R1**. Không thể tái tạo chính xác model áo đã train nếu thiếu dữ liệu và checkpoint gốc. `scripts/train_labcoat.py` là script train của nhóm nếu có dataset thích hợp; dùng `python scripts/train_labcoat.py --help` để xem tham số.

## 5. Chạy hệ thống bằng Dashboard (cách chính)

### 5.1. Khởi động

```powershell
python .\src\dashboard\server.py --port 8000
```

Mở <http://127.0.0.1:8000>. Có thể dùng script `.\scripts\run_dashboard.ps1` (chạy từ gốc project; nếu mở trình duyệt trước lúc server sẵn sàng, tải lại trang). Giữ terminal server hoạt động. Không cần mở một terminal pipeline riêng.

### 5.2. Chọn nguồn video hoặc camera

| Video có sẵn | Camera USB |
|---|---|
| Chọn Video có sẵn; tải MP4/AVI/MOV từ máy (giới hạn 1 GB) hoặc nhập đường dẫn video trên máy server. | Cắm camera vào máy chạy server, chọn Camera USB, nhập index 0/1/2 tùy thiết bị. |
| Có thể chọn lưu video đã xử lý. | Đóng ứng dụng đang dùng camera, bật quyền camera của Windows cho ứng dụng desktop. |
| Khi chạy hết video, pipeline kết thúc. | Nhấn Dừng demo để đóng camera; không cần cấp quyền camera trên trình duyệt. |

### 5.3. Vẽ vùng giám sát (Zone Editor)

1. Chọn nguồn, dừng phiên demo nếu đang chạy.
2. Nhấn **Vẽ vùng giám sát**. Hệ thống lấy khung hình gốc từ video/camera, không cần chạy YOLO. Có thể chọn thời điểm trong video và lấy lại ảnh.
3. Nhấn **+ Vùng mới**, đặt ID duy nhất, chọn `general` cho R1/R3 hoặc `restricted` cho R2.
4. Bấm ít nhất ba đỉnh theo thứ tự quanh biên; kéo đỉnh để sửa, lùi đỉnh nếu cần; nhấn **Hoàn tất vùng**. Vẽ thêm các vùng nếu cần.
5. Nhấn **Lưu và sử dụng vùng**. YAML được lưu vào `configs/dashboard_zones/zones_*.yaml`, không ghi đè file gốc. Có thể nạp lại file YAML từ danh sách.

Tọa độ polygon được chuẩn hóa theo chiều rộng và chiều cao khung hình, trong khoảng 0–1. File `configs/zones.yaml` gốc chỉ có vùng `general`, nên phải vẽ vùng `restricted` trước khi kiểm thử R2. Profile All tắt `full_frame_fallback`, vì vậy cần khai báo `general` để R1/R3 hoạt động. Không dùng polygon của góc quay cũ cho camera mới. Khi đổi vị trí camera, vẽ lại vùng. Editor không thay đổi vùng trong lúc pipeline chạy.

### 5.4. Chạy và theo dõi

Chọn chế độ (Tracking / R1 / R2 / R3 / All), thiết bị CPU hoặc CUDA 0, kiểm tra model trong Cấu hình nâng cao, sau đó nhấn **Bắt đầu demo**. Để chạy thử lần đầu, chọn Tracking với `imgsz=416`, stride 1 hoặc 2; nếu CPU chậm, thử 320/stride 2. Giảm kích thước ảnh hoặc bỏ frame có thể giảm chất lượng tracking. Dashboard hiển thị JPEG cập nhật định kỳ, không đảm bảo 30 FPS.

| Profile | File cấu hình |
|---|---|
| Chỉ phát hiện & tracking | `configs/rules_fusion_smoke.yaml` |
| R1 | `configs/rules_r1_test.yaml` |
| R2 | `configs/rules_r2_test.yaml` |
| R3 | `configs/rules_r3_pose_test.yaml` |
| All | `configs/rules_dashboard_all.yaml` |
| Original | `configs/rules.yaml` |

Xem bounding box, ID, vùng, thống kê FPS/cảnh báo, lịch sử, ảnh/clip minh chứng. Chọn dừng hoặc để video kết thúc. Dừng server bằng Ctrl+C sau khi dừng demo.

## 6. Chạy từ dòng lệnh (tùy chọn)

Thực hiện tại thư mục gốc, sau khi đã chuẩn bị video, model, vùng tương ứng.

**Kiểm thử tích hợp Detection + ByteTrack (không cần model áo):**

```powershell
python .\src\pipeline\runner.py --source .\data\zone_test.mp4 --weights yolo11n.pt --rules .\configs\rules_fusion_smoke.yaml --zones .\configs\zones.yaml --device cpu --imgsz 416 --max-frames 120 --out .\runs\smoke_tracking --show
```

**Chạy cả ba luật:** thay `configs/zones.yaml` trong lệnh dưới bằng YAML đã vẽ có cả `general` và `restricted` cho video đang dùng.

```powershell
python .\src\pipeline\runner.py --source .\data\zone_test.mp4 `
  --weights yolo11n.pt --lab-coat-weights .\models\labcoat_best.pt `
  --pose-weights yolo11n-pose.pt --rules .\configs\rules_dashboard_all.yaml `
  --zones .\configs\zones.yaml --device cpu --imgsz 512 `
  --out .\runs\demo_all --show
```

Đổi `--source 1` để dùng camera index 1. Nhấn Q trong cửa sổ OpenCV hoặc Ctrl+C để dừng. `--tracker simple` chỉ là IoU tracker dự phòng cho smoke test, không thay thế ByteTrack khi đánh giá chính thức. `--no-save-video` bỏ lưu video annotated.

**Kiểm thử riêng module Tracking/Rule Engine bằng script của nhóm (ví dụ R1):**

```powershell
python .\scripts\test_tracker.py --video .\data\zone_test.mp4 `
  --weights yolo11n.pt --lab-coat-weights .\models\labcoat_best.pt `
  --zones .\configs\zones.yaml --rules .\configs\rules_r1_test.yaml `
  --out .\runs\r1_validation --imgsz 512 --device cpu --show
```

Đây là công cụ kiểm thử độc lập, không phải Dashboard pipeline. Không dùng chung thư mục output cho các lần chạy khác nhau nếu cần so sánh kết quả.

### 6.3. Pose Assist — hỗ trợ ByteTrack (tùy chọn)

Bật ô **Pose Assist · hỗ trợ ByteTrack** trước khi chạy demo. Tính năng áp dụng cho mọi profile, kể cả chỉ tracking, không yêu cầu model áo blouse nếu R1 tắt. Có thể bỏ chọn để trở lại baseline. Khi R3 cần pose, model chỉ chạy một lần mỗi frame và kết quả được dùng chung.

- Dùng `yolo11n-pose.pt` có sẵn, đọc bbox, confidence và 17 keypoint COCO. Không yêu cầu thêm thư viện.
- Chỉ dùng pose có confidence bbox tối thiểu 0,60 (hoặc ngưỡng tracker/rule cao hơn) và ít nhất hai điểm thân trên tin cậy, gồm ít nhất một vai. Ngưỡng keypoint là 0,50. Không yêu cầu đầu gối/cổ chân.
- Với box Detection khớp duy nhất (IoU ≥ 0,50), giữ nguyên hình học box; nếu score yếu hơn ngưỡng, dùng score bbox thực tế của pose. Nếu không có box Detection tương ứng và không chồng lấn đáng kể với người khác, bổ sung box pose cho ByteTrack. Trường hợp mơ hồ thì không thêm box.
- Không gán lại ID thủ công, không dự đoán chân bị khuất, không thay đổi logic FSM/R1/R2/R3. Do R2 dùng bottom-center bbox, vùng bị che chân vẫn có thể làm sai lệch điểm kiểm tra.
- `status.json`, `summary.json` và Dashboard hiển thị `added`, `confirmed`, `suppressed`: số lượt xử lý box theo frame, không phải số người duy nhất hoặc số ID switch.
- Tốn thêm inference nếu profile trước đây không dùng pose. Với profile đã dùng pose cho R3, chỉ thêm chi phí fusion và không chạy model pose lần thứ hai. Không đảm bảo giữ ID khi người bị che hoàn toàn hoặc giao nhau; đây không phải ReID hay bộ so khớp skeleton theo thời gian.

CLI: thêm `--pose-assist --pose-weights yolo11n-pose.pt` vào lệnh `runner.py` hoặc `test_tracker.py`.

**So sánh A/B** (cùng video, model, kích thước ảnh, thiết bị, cấu hình vùng và tracker; chỉ thay chế độ fusion). Ví dụ PowerShell với profile chỉ tracking:

```powershell
$common = @('--video', '.\data\zone_test.mp4', '--weights', 'yolo11n.pt', '--pose-weights', 'yolo11n-pose.pt', '--zones', 'configs/zones.yaml', '--rules', 'configs/rules_fusion_smoke.yaml', '--imgsz', '512', '--device', 'cpu')
python .\scripts\test_tracker.py @common --out runs/pose_baseline
python .\scripts\test_tracker.py @common --out runs/pose_assist --pose-assist
```

So sánh `tracks.csv`, `summary.json` (unique_track_ids, median_track_life_sec, short_tracks_lt_1s, processing_fps). Để đo ID switch, IDF1, HOTA hoặc recall thật sự, cần ground truth có ID theo từng frame và ghép prediction với ground truth; số ID duy nhất không phải số ID switch. Hai lệnh trên cùng chạy pose để cô lập tác động của fusion; để đo chi phí chạy thêm pose trên profile tracking, bỏ `--pose-weights` khỏi baseline. Kiểm tra thêm `pytest -q tests/test_pose_fusion.py tests/test_dashboard_demo.py`.

## 7. Kiểm thử và đánh giá

### 7.1. Kiểm thử tự động

```powershell
python -m pytest -q
```

`pytest.ini` đã thiết lập `testpaths = tests` và `pythonpath = src`. Để xem chi tiết hoặc kiểm tra riêng module:

```powershell
python -m pytest -v tests/test_rules.py tests/test_r1_smoke.py tests/test_r2_smoke.py tests/test_r3_pose.py
python -m pytest -v tests/test_dashboard_demo.py tests/test_dashboard_zones.py
```

Các test bao gồm: chuẩn bị/kiểm tra dataset, detector fusion bằng đối tượng giả, hình học và pose association, FSM và R1/R2/R3, event schema, log và minh chứng, thống kê/đánh giá, API start-stop/upload, lấy khung hình video, kiểm tra polygon và lưu/nạp YAML. Có test chống dùng model sai lớp hoặc sai task cho R1.

**Kết quả sau cập nhật Pose Assist:** `123 passed` trên Linux, dùng các dependency có sẵn trong môi trường kiểm thử. Một số test dùng model/camera/tiến trình giả, không yêu cầu weights YOLO thật. Không đồng nghĩa đã kiểm thử thành công cài mới Python 3.12 trên Windows, inference YOLO/ByteTrack thật, GPU hay camera vật lý. Thử phân giải/cài toàn bộ requirements trong môi trường wrap-up không thành công do kho package không cung cấp phiên bản yêu cầu tại đây; các phiên bản core đã đối chiếu PyPI. Cần chạy các bước 3.4 và 7.2 trên máy demo trước khi nộp.

### 7.2. Checklist kiểm thử thực tế trước khi nộp

- [ ] Tạo môi trường mới, cài `requirements.txt`, `pip check` không báo xung đột, import thư viện và khởi tạo ByteTrack thành công.
- [ ] Chạy `python -m pytest -q`, không có test thất bại.
- [ ] Mở Dashboard, chạy Tracking với video thật; kiểm tra bbox, ID, frame tăng và nút Dừng.
- [ ] Vẽ `general` và `restricted`; lưu, nạp lại YAML; kiểm tra vùng đúng với hình ảnh nguồn.
- [ ] R1: mặc/không mặc áo trong vùng general; đủ thời gian xác nhận mới cảnh báo.
- [ ] R2: vào vùng restricted đủ thời gian; ra ngoài hoặc đi qua ngắn để kiểm tra grace/FSM.
- [ ] R3: so sánh điện thoại gần cổ tay với trường hợp đặt trên bàn; kiểm tra cảnh báo theo profile pose.
- [ ] Chạy All với đầy đủ model và vùng; kiểm tra log, minh chứng và xuất CSV.
- [ ] Thực hiện lại với camera USB vật lý; dừng rồi mở lại để kiểm tra giải phóng camera.

### 7.3. Kết quả đầu ra

Mỗi phiên Dashboard tạo một thư mục `runs/demo_.../`, bao gồm:

| File/thư mục | Nội dung |
|---|---|
| `status.json`, `live.jpg` | Trạng thái và khung hình hiện tại |
| `pipeline.log` | Log tiến trình, lỗi model hoặc camera |
| `events.jsonl` | Các sự kiện đã xác nhận và bản cập nhật minh chứng (khi có sự kiện) |
| `evidence/` | Ảnh snapshot và clip (khi có cảnh báo) |
| `pipeline_summary.json` | Số frame, số sự kiện, FPS, độ trễ xử lý |
| `rules_used.yaml`, `zones_used.yaml` | Bản sao cấu hình dùng trong phiên |
| `pipeline_annotated.mp4` | Video đã xử lý, nếu bật lưu |
| `reviews.json` | Nhãn review TP/FP khi người dùng đánh giá cảnh báo |

### 7.4. Đánh giá định lượng

Tạo ground truth cho video của nhóm. Ví dụ định dạng (chỉ minh họa, không phải số liệu thực nghiệm):

```json
{
  "video_duration_sec": 30,
  "events": [{"rule_id": "R2", "start_sec": 5.0, "end_sec": 10.0}]
}
```

Lưu thành `data/test_ground_truth/zone_test.json`, sửa theo nhãn thực tế và chạy sau khi có lượt demo tương ứng:

```powershell
python .\src\evaluation\evaluate.py --run .\runs\demo_all --gt .\data\test_ground_truth\zone_test.json --tolerance 2.0 --out .\reports\evaluation
```

Kết quả: `metrics.json`, `metrics.csv`, `metrics.md`. Precision/Recall dựa trên ghép cảnh báo và ground truth; nhãn review TP/FP chỉ tính Precision trên cảnh báo được review nếu không có ground truth. Không suy diễn độ chính xác hoặc FPS từ số test pass.

## 8. Xử lý lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `No module named 'trackers'` / `cv2` | Kiểm tra Python bằng `python -c "import sys; print(sys.executable)"`; kích hoạt đúng `.venv` rồi `python -m pip install -r requirements.txt`. |
| `No matching distribution found ... +cpu` | Dùng requirements mới, không khóa hậu tố CPU. Cài cặp torch/torchvision bằng kho CPU chính thức trước. |
| Không tìm thấy model áo / sai lớp model | Chép đúng checkpoint `lab_coat`, chọn đường dẫn ở cấu hình nâng cao; không dùng `best.pt` hand pose. |
| Không tải được `yolo11n.pt` | Kiểm tra Internet hoặc chép weights COCO chính thức vào gốc dự án. |
| Camera không mở | Thử index khác, quyền camera Windows, đóng ứng dụng dùng camera. |
| R2 không phát cảnh báo | Vẽ vùng `restricted`, chọn profile bật R2, kiểm tra điểm neo và thời gian xác nhận. |
| CUDA không khả dụng | Chọn CPU hoặc cài PyTorch CUDA theo trang chính thức và kiểm tra driver. |
| Dashboard không vào được | Giữ server chạy, truy cập đúng port, Ctrl+F5. Nếu port bận, dùng `--port 8001` và truy cập cổng tương ứng. |
| Clip không phát trên browser | Kiểm tra codec, dùng VLC hoặc cài FFmpeg tùy chọn; xem `pipeline.log` và trạng thái clip. |

## 9. Giới hạn và lưu ý

- Kết quả phụ thuộc góc quay, ánh sáng, che khuất, chất lượng model, tốc độ xử lý và ngưỡng trong YAML. Cảnh báo là hỗ trợ giám sát, không thay thế người phụ trách an toàn.
- Dashboard chỉ dành cho máy cục bộ, mặc định bind `127.0.0.1`, chưa có xác thực. Không mở server ra mạng công cộng; bảo vệ hình ảnh người thật và dữ liệu minh chứng.
- Bản wrap-up bỏ các thư mục patch QA cũ trùng mã nguồn khỏi ZIP, giữ các báo cáo và ghi chú kỹ thuật trước đây trong `reports/technical_notes/`. README này là hướng dẫn cài đặt chính. Không đưa `.venv`, cache hay dữ liệu phát sinh trong `runs/` vào Git; lưu riêng checkpoint training/video cần thiết theo quy định của nhóm.

## 10. Tài liệu thư viện

- Ultralytics YOLO: <https://docs.ultralytics.com/>
- Roboflow Trackers: <https://pypi.org/project/trackers/2.7.0/>
- Supervision: <https://pypi.org/project/supervision/0.32.0/>
- PyTorch: <https://pytorch.org/get-started/locally/>
- OpenCV: <https://docs.opencv.org/>
