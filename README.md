# Super-resolution ×6: PlanetScope 3 m → SkySat 0.5 m (cảnh cảng biển)

## 1. Tổng quan

- Pipeline SR ×6: chuẩn bị dữ liệu → train → inference, từ GeoTIFF PlanetScope 3 m (4 band UInt16) ra lưới 0.5 m.
- Model: SwinIR-M pretrained (DF2K ×3), stem 4 kênh và đầu ×6 mới, train trên các cặp đã căn chỉnh và hài hoà bức xạ. Mỗi tile được ghép tần số thấp với bicubic khi inference.
- **Kết quả chính (trung thực):** trên cảnh kiểm định 0330, model nộp **chưa vượt bicubic**.
  - PSNR-bc (SR' − bicubic) = −0.074 dB, CI 95 % [−0.122, −0.024].
  - Ngưỡng tự đặt "SR > bicubic" (Δ ≥ 0.1 dB và cận dưới CI > 0) **không đạt**.
  - Toàn bộ biến thể đã thử và lý do được ghi ở §6.
- Ảnh test: `outputs/test_sr/port_20260120_070809_ssc10_u0001_20260120_033555_04_24bd_pss_sr.tif` (EPSG:32649, 0.5 m, UInt16, 4 band); tải bản zip theo link ở §11.

## 2. Dữ liệu

- 5 cảnh: 4 cặp LR–HR (0330, 0727, 0802, 1002) + 1 ảnh test chỉ có LR (0120).
- Định dạng: 4 band UInt16, nodata 0. Thứ tự band ánh xạ 1:1 giữa LR và HR (kiểm bằng tương quan); tên band chưa được xác nhận, band 4 giống NIR.
- LR và HR của một cặp chụp **khác thời điểm**: tàu đến/đi, sóng, glint, mây.
- Kiểm định: leave-one-scene-out, **fold chính F0330** (train 0727, 0802, 1002; val 0330). Ảnh test chỉ dùng trong `run.py`, không dùng cho thống kê, train hay chọn model.
- Ký hiệu dùng trong code và báo cáo: **m1** = SwinIR-M fine-tune từ checkpoint ×3 (model nộp); **m2** = SwinIR-S train từ đầu (biến thể #3, không nộp); **F0330** = fold có val là cảnh 30/03 (tên fold = "F" + MMDD của cảnh val); **ALL** = train cả 4 cảnh, không có val; **SR'** = output model sau ghép tần số thấp.

## 3. Vấn đề dữ liệu và cách xử lý

| # | Vấn đề | Cách xử lý | Lý do |
|---|---|---|---|
| 1 | CRS khác nhau theo cảnh (32651 / 32649 / 32648 / 32649, test 32650); đề bài ghi EPSG:32649 | Xử lý mỗi cảnh trên CRS gốc. Riêng file nộp reproject sang EPSG:32649 (cubic, lưới bội 0.5 m); bản CRS gốc giữ ở `outputs/test_sr/native/` | Theo đề bài; chỉ resample một lần, ở bước cuối |
| 2 | Pixel LR không đúng 3 m; HR đúng 0.5 m trên cùng bounds | Ghép LR–HR theo toạ độ địa lý, không nội suy HR | Không làm mờ target; trôi < 0.1 px HR trong một patch |
| 3 | Quan hệ bức xạ LR→HR khác theo cảnh | Target HR_t = (HR − b)/a, fit Theil–Sen theo cảnh × band trên mẫu cân bằng nước / không nước; chuẩn hoá theo thống kê train của fold. Output ở miền bức xạ LR (g = identity) | Model không đoán được hệ số riêng của cảnh test từ LR; tách "chi tiết" khỏi "độ sáng" |
| 4 | HR band 4 kẹp sàn = 1 trên nhiều pixel nước (0330: 28.5 %, 1002: 19.6 %) | Giữ trong loss và metric; output clip ≥ 1 | HR thật mang giá trị đó; loại đi thì mất phần lớn mặt nước band 4 |
| 5 | Thay đổi theo thời gian, mây một ảnh, glint | Mask độc lập với model (`make_masks.py` v2.1: mã 0 dùng được, 1 nodata, 2 thay đổi, 3 mây một ảnh, 4 vành). **Cùng mask** cho loss và cho metric của mọi phương pháp | Không chấm lỗi do cảnh thay đổi |
| 6 | Lệch hình học: global tới ~15 m, còn lệch dư cục bộ 1–5 px HR trên khoảng 70 % patch đất | Dịch global nguyên px HR theo cảnh; loss chịu lệch ±3 px HR (chọn (0,0) khi chênh ≤ 5 %) | Lệch dư là thuộc tính của cặp dữ liệu (đo trên dữ liệu train), không do model |
| 7 | HR lưu theo dòng, không nén; output test lớn | Chuyển HR sang tiled một lần; ghi output BigTIFF, tile 512, ZSTD | I/O và kích thước file |
| 8 | Nodata lớn: 0330 khoảng 40 %, test khoảng 37 % | Giữ patch khi ≥ 50 % pixel dùng được; output khôi phục nodata = 0 trên cả 4 band | |
| 9 | Fit bức xạ ban đầu của 1002 bị pixel nước chi phối (a = 0.12–0.22), làm HR_t trên đất sáng gấp khoảng 4 lần | Fit lại cả 4 cảnh với mẫu cân bằng nước / không nước | Phát hiện qua quét patch (248 patch bị cờ, đều ở 1002) |
| 10 | Mức sản phẩm (DN / TOA / SR), hệ số scale, thời điểm chụp không có trong file | Không giả định; mọi metric tính trên DN, có hiệu chỉnh affine theo band | Còn mở |
| 11 | Cặp 0330 kém nhất quán nhất: tương quan LR↔HR sau khớp độ mờ 0.554, các cảnh train 0.665–0.720; thay đổi 21.5 %, vành 13.6 % | Không lọc; báo cáo | Giới hạn trần đo được trên 0330 (§6, §8) |

Bản đồ vùng (nước / đất / tàu) dùng Otsu band 4 theo cảnh. Mái tối, bóng và nhựa đường trên đất có thể bị gán là nước; tàu > 500 px LR hoặc chạm cầu cảng không được gán là tàu.

## 4. Phương pháp

1. **Chuẩn bị** (`scripts/run_dataset_flow.py`): chuyển tiled → bản đồ vùng → đăng ký global shift và kiểm theo patch → fit bức xạ → cắt patch (64 px LR / 384 px HR) → fold + trọng số sampler (nước / đất / mixed mỗi loại 1/3) → khối val cố định.
2. **Model:** SwinIR-M classical (vendor `network_swinir.py`, nguồn và license ở `third_party_licenses/`), `in_chans = 4`. Khởi tạo từ checkpoint DF2K ×3: `conv_first` lấy trung bình RGB; đầu PixelShuffle ×3 → ×2 mới.
3. **Train (công thức nộp):**
   - 2500 iter, batch 8 (micro 4 × 2), **body đóng băng suốt run** (chỉ `conv_first`, đầu ×6 và `conv_last` học).
   - Adam (0.9, 0.99), lr 2e-4, cosine; bf16; EMA 0.999; lấy **checkpoint cuối** (không chọn theo val).
   - Loss L1 có mask, chịu lệch ±3 px HR. Augment flip / rot90.
   - Số iter 2500 lấy từ đỉnh val trong một run dài hơn (§6); vì vậy số F0330 hơi lạc quan.
4. **Inference** (`run.py`): tile 128 px LR, chồng 16 px, ghép bằng ramp tuyến tính.
   - Trên mỗi tile áp **ghép tần số thấp với bicubic**: SR' = SR + up6(G_σ ∗ pool6(bicubic − SR)), σ = 2.5 px LR (độ mờ thêm của LR so với HR, đo trên 3 cảnh train).
   - Ý nghĩa: phần tần số thấp lấy từ bicubic, phần cao tần lấy từ model. Đây là ghép tần số, không phải ràng buộc nhất quán LR kiểu Wald.
   - Sau đó: blend → g → làm tròn → clip [1, 65535], nodata = 0. Ghi bản native rồi reproject sang EPSG:32649.

## 5. Giao thức đánh giá

- Toàn cảnh 0330, mask mã 0 & HR hợp lệ & SR hợp lệ (cùng mask cho mọi phương pháp), 115 485 083 pixel.
- HR dịch theo global shift của cảnh (+D px HR). Miền: DN sau g (identity).
- **PSNR-bc** = PSNR sau khi fit affine y ≈ a·x + b theo band trên toàn cảnh, cho từng phương pháp (đo chi tiết không gian, không đo độ sáng tuyệt đối). R_b = p99.9 HR của 3 cảnh train = 5458 / 6145 / 6727 / 7073.
- Ngưỡng "SR > bicubic": Δ PSNR-bc (trung bình band) ≥ 0.1 dB **và** cận dưới CI 95 % > 0. CI dùng block bootstrap: khối 256 px LR, 1000 lần lặp, 89 khối.
- Kiểm pipeline: bicubic chạy qua đường SR cho ra đúng metric bicubic tính trực tiếp.

## 6. Kết quả

### 6.1 Bảng chính (F0330, toàn cảnh 0330, g identity, HR dịch +D)

| Phương pháp | PSNR-bc b1 / b2 / b3 / b4 | PSNR-bc TB | Δ so với bicubic [CI 95 %] | SSIM TB | cPSNR TB | PSNR thô TB |
|---|---|---|---|---|---|---|
| Bicubic | 32.96 / 31.92 / 31.29 / 30.93 | 31.78 | — | 0.862 | 31.85 | 26.16 |
| SR thô (không ghép) | 32.87 / 32.08 / 30.94 / 29.90 | 31.45 | −0.323 [−0.43, −0.22] | 0.894 | 31.16 | 25.29 |
| **SR' nộp (ghép tần số thấp)** | 32.88 / 31.85 / 31.17 / 30.91 | 31.70 | **−0.074 [−0.122, −0.024]** | 0.865 | 31.72 | 26.12 |

Nhận xét:
- SR' kém bicubic ít, nhưng có ý nghĩa thống kê. SR thô có SSIM cao hơn, chủ yếu ở b1 trên nước, nhưng PSNR-bc thấp hơn vì lệch mức NIR (+226 DN trên nước).
- Ghép tần số thấp cải thiện +0.249 dB, CI [+0.146, +0.355] so với SR thô. Quy tắc giữ bước này được khai báo trước khi chạy.

### 6.2 Phân tích theo lớp và theo tần số (chẩn đoán, không phải metric chính)

- **Theo lớp, mỗi lớp fit affine riêng:**
  - SR' gần bằng bicubic: nước −0.06 / −0.05 / −0.16 / −0.08 dB, đất −0.04 / +0.02 / −0.03 / −0.00 dB.
  - SR thô thắng trên nước ở b1 / b3 (+1.3 / +0.9 dB). Phần thắng này là **hiệu chỉnh mức và cấu trúc thấp tần học từ target**, không phải chi tiết cao tần; bước ghép loại bỏ nó.
- **Theo tần số** (sai số sau affine, tách bằng cùng toán tử thấp tần):
  - Phần SR' còn thua là **cao tần trên đất**: MSE cao hơn bicubic +2.8 / +2.4 / +4.0 / +1.5 %.
  - Trên nước, cao tần của SR' tốt hơn bicubic (−12 / −3 / −1 / −2 %).
- **16 khối val dùng khi train** (89 % nước) cho +0.30 dB, trong khi toàn cảnh (67 % nước) cho −0.32 dB. Chênh lệch chủ yếu do **thành phần lớp**. Val trong vòng train vì vậy không đại diện cho toàn cảnh.

### 6.3 Nhật ký biến thể trên val duy nhất 0330 (theo thứ tự thời gian)

| # | Biến thể | Quy tắc khai báo trước | Kết quả | Quyết định |
|---|---|---|---|---|
| 1 | SwinIR-M pretrained, 50k iter, mở body sau 5k | Dừng khi val tụt > 0.2 dB | Val đỉnh +0.30 ở 2500, rồi −1.19 ở 22.5k | Dừng; số iter 2500 lấy từ đỉnh val |
| 2 | SwinIR-M pretrained, 2500 iter, body đóng băng | Ngưỡng SR > bicubic | −0.323 [−0.43, −0.22] | Trượt |
| 3 | SwinIR-S train từ đầu, 100k iter | Như #1 | Cùng kiểu lỗi, NIR âm ngay từ đầu | Dừng ở khoảng 61.6k |
| 4 | #2 + ghép tần số thấp | Giữ nếu cận dưới CI Δ(SR' − SR) > 0 | +0.249 [+0.146, +0.355]; so với bicubic −0.074 [−0.122, −0.024] | Giữ bước ghép; ngưỡng trượt |
| 5 | Bỏ patch nước khỏi sampler + ghép | Δ ≥ 0.1, CI hiệu chỉnh cho k = 3; Δ nước ≥ −0.1; cao tần nước ≤ 1.1 × bicubic | −0.153 [−0.217, −0.087]; Δ nước −0.17 | Trượt; không dùng |
| 6 | Model 4 cặp (công thức #4, 5000 iter) | Kiểm ổn định khai báo trước: 4 cặp ≥ F0330 − 0.1 trên cảnh train và > bicubic trên 0330 | 0727 / 0802 / 1002 đạt; **0330 −0.093** | Trượt điều kiện trên 0330 → **nộp model F0330** |

- Số liệu F0330 là **lạc quan**: số iter 2500, quyết định giữ bước ghép và lựa chọn sampler đều đặt từ val 0330.
- Với k = 3 biến thể được chấm theo ngưỡng, không có kết luận "SR tốt hơn bicubic" nào đứng vững.
- Model nộp là model F0330, nên các cảnh train của nó (0727, 0802, 1002) không dùng làm bằng chứng tổng quát hoá.

## 7. Ảnh so sánh (`outputs/samples/`)

Quy tắc chọn crop được khai báo trước khi có kết quả SR. Mỗi crop 256 × 256 px HR (128 m), bố cục **LR 3 m (nearest ×6) · Bicubic · SR' · HR 0.5 m**. HR hiển thị ở miền target (HR − b)/a để cùng miền bức xạ với LR; mỗi hàng dùng chung một stretch p2–p98 tính trên cả 4 panel (chỉ ảnh hưởng hiển thị; giao thức ban đầu lấy stretch từ HR, nhưng trên mặt nước HR chỉ dao động vài DN nên các panel khác bị bão hoà). Ảnh RGB dùng band 3-2-1 theo thứ tự **do người dùng khai báo** (tên band chưa xác nhận). Toạ độ: `outputs/samples/crops.csv`.

| Crop | Quy tắc | Δ PSNR-bc (crop) | Nhận xét |
|---|---|---|---|
| ![](outputs/samples/1_ship_rgb.png) | Tàu lớn nhất, trong vùng không đổi | +0.93 | Vật thể sáng và cầu nối: SR' cho mép gọn hơn bicubic và gần HR hơn về hình khối, nhưng không dựng lại cấu trúc bên trong mà HR có (tỉ lệ ×6 vượt quá lượng thông tin trong LR) |
| ![](outputs/samples/2_land_rgb.png) | Đất có năng lượng gradient HR cao nhất | −0.22 | Bề mặt nhiều kết cấu nhỏ: SR' tăng tương phản các mảng nhưng mảng không trùng vị trí đốm thật trong HR → bị phạt. Đây là điểm yếu chính (cao tần trên đất, §6.2) |
| ![](outputs/samples/3_water_rgb.png) | Nước, năng lượng gradient trung vị | +0.00 | Mặt nước: HR gần như phẳng (band 4 phần lớn ở sàn = 1). LR và bicubic mang kết cấu nhiễu của LR; SR' giữ kết cấu đó (không khử nhiễu được) và thêm một **lưới sọc mảnh, đều** — artifact bàn cờ của đầu upsample PixelShuffle mới (xem rõ ở bản band 4). Biên độ nhỏ, nên điểm gần bằng bicubic |
| ![](outputs/samples/4_failure_rgb.png) | Δ âm nhất (quy tắc dùng điểm SR, chỉ để minh hoạ hạn chế) | −0.59 | Mép cầu cảng: SR' làm mép sắc hơn, nhưng vị trí mép và vật trên cầu khác HR (lệch dư cục bộ / thay đổi theo thời gian) → ảnh sắc bị phạt nặng hơn ảnh mờ |

Bản band 4 (xám) của mỗi crop: `outputs/samples/<id>_<rule>_b4.png`.

## 8. Hạn chế

- Không vượt bicubic trên 0330 theo PSNR-bc. Phân tích chỉ ra:
  - cao tần do model sinh trên đất không trùng chi tiết HR;
  - cặp 0330 có lệch dư cục bộ và thay đổi theo thời gian nhiều nhất;
  - SwinIR classical không có đường tắt từ ảnh LR sang output, nên mức bức xạ do model tự sinh lại (đã xử lý bằng bước ghép tần số thấp).
- Chỉ có một cảnh val. Mọi lựa chọn đặt từ 0330 làm số liệu lạc quan; không có kiểm độc lập.
- Grid 0.5 m không có nghĩa là độ phân giải hiệu dụng 0.5 m.
- Trên vùng phẳng (mặt nước), output có artifact lưới sọc đều do đầu upsample PixelShuffle mới chỉ train 2500 iter với body đóng băng; biên độ nhỏ nhưng nhìn thấy được khi tăng tương phản (crop 3).
- Ảnh test được reproject (cubic) từ EPSG:32650 sang EPSG:32649 nên có thêm một lần nội suy; bản gốc giữ ở `native/`.
- Bản đồ vùng là xấp xỉ (§3).

## 9. Inference

```bash
# 1. Lấy code
git clone <url repo> super_resolution && cd super_resolution

# 2. Môi trường Python 3.10
conda create -n satsr python=3.10 -y && conda activate satsr

# 3. torch từ index wheel của PyTorch (bản đã dùng: 2.5.1 + CUDA 12.4)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
#    máy không có GPU NVIDIA: --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 4. Weights: tải swinir-m_x6_v1_06-12.pth từ link ở §11, đặt vào weights/
mkdir -p weights        # -> weights/swinir-m_x6_v1_06-12.pth

# 5. Inference
python run.py --input <thư mục ảnh 3m> --output <thư mục kết quả>
# tuỳ chọn: --weights <file.pth> (mặc định weights/swinir-m_x6_v1_06-12.pth); --bicubic (kiểm pipeline, không cần weights)
```

- Input: mọi `*.tif` trong `--input`, PlanetScope 4 band UInt16 (sai định dạng thì dừng).
- Mỗi `<stem>.tif` cho ra `<output>/<stem>_sr.tif` (EPSG:32649) và `<output>/native/<stem>_sr_native.tif` (CRS gốc).
- Ảnh test (50383 × 20954 px output) chạy khoảng 10 phút + reproject trên RTX 4060 Laptop 8 GB (bf16). Trên CPU chạy được (float32) nhưng chậm hơn nhiều và số có thể lệch rất nhỏ so với bản nộp.
- Kết quả của chúng tôi trên ảnh test có sẵn để đối chiếu (link zip ở §11).

## 10. Train lại

Dữ liệu và checkpoint SwinIR ×3 nằm ở thư mục **cha** của repo: `../data/raw/` (`planet_3m/`, `skysat_0.5m/`), `../SwinIR/model_zoo/swinir/001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth`. Đường dẫn tính tương đối theo vị trí repo trong `satsr/data/config/general_configs.py` (`CODE_ROOT`, `PROJECT_ROOT`); `run.py` chỉ cần repo + weights.

Checkpoint ×3: `mkdir -p ../SwinIR/model_zoo/swinir && wget -P ../SwinIR/model_zoo/swinir https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth`

```bash
# 1. Mask thay đổi / mây (v2.1, k = 3) -> data/interim/masks_v21/
python scripts/masks/make_masks.py --folder ../data/raw --out ../data/interim/masks_v21 --k 3
# 2. Luồng dữ liệu (tiled, vùng, đăng ký, fit bức xạ, patch, fold, khối val) + bicubic baseline
python -m scripts.run_dataset_flow --evaluate
# 3. Train F0330 (khoảng 25 phút, RTX 4060 Laptop 8 GB)
python train.py --model m1 --fold F0330 --iters 2500 --micro-batch 4 --freeze-iters 2500
# 4. Đánh giá + ngưỡng SR > bicubic, có ghép tần số thấp như run.py (bỏ --lfa để chấm SR thô)
python evaluate.py --weights runs/m1_f0330/<run_id>/final.pth --lfa --reference <bicubic run id>
# 5. (Tuỳ chọn) model 4 cặp, khoảng 50 phút
python train.py --model m1 --fold ALL --iters 5000 --micro-batch 4 --freeze-iters 5000
# 6. Ảnh so sánh outputs/samples/ (crop chọn theo quy tắc, dùng SR native của bước 4)
python -m scripts.make_samples --sr runs/sr_eval/<run id bước 4>/sr/<stem 0330>_identity_sr_native.tif
# 7. Đóng gói weights cho run.py
cp runs/m1_f0330/<run_id>/final.pth weights/swinir-m_x6_v1_06-12.pth
```

`--drop-water` của `train.py` đặt trọng số sampler của patch nước bằng 0 (biến thể #5 ở §6.3).

### Đánh giá (`evaluate.py`)

| Tham số | Ý nghĩa |
|---|---|
| (không có `--weights`) | Bicubic trên cảnh val của cả 4 fold (hoặc các fold trong `--folds`); kết quả ở `runs/bicubic_baseline/<run id>/` |
| `--weights <file.pth>` | Model đã train, chỉ chấm trên cảnh val của fold đã train nó; kết quả ở `runs/sr_eval/<run id>/` |
| `--lfa` | Ghép tần số thấp với bicubic trên mỗi tile, giống `run.py` (chỉ dùng với `--weights`) |
| `--params` | Dùng trọng số G thay cho trọng số trung bình trượt (EMA, mặc định) |
| `--reference <run id>` | Run bicubic trong `runs/bicubic_baseline/` để kiểm "SR > bicubic": Δ PSNR-bc và CI 95 % block bootstrap trên cùng khối, cùng mask |
| `--folds F0330 ...` | Chọn fold cho bicubic |
| `--run-id <tên>` | Tên thư mục run (mặc định là timestamp) |

Mỗi run ghi `metrics.csv` (mỗi dòng một metric × band × có / không dịch HR, kèm miền, mask, R_b), `log.json` (R_b, global shift, g, kết quả so với bicubic), `blocks_<fold>_<g>.npz` (mô-men theo khối cho bootstrap) và ảnh SR native trong `sr/`. Ví dụ ra số của §6.1:

```bash
python evaluate.py --folds F0330 --run-id bicubic_f0330                       # bicubic
python evaluate.py --weights weights/swinir-m_x6_v1_06-12.pth --lfa --reference bicubic_f0330   # SR' nộp
```

Checkpoint khởi tạo: SwinIR `001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth` (sha256 `6eca3aee…09c7`).

## 11. Trọng số

- File: `weights/swinir-m_x6_v1_06-12.pth`. Đây là model F0330 (`runs/m1_f0330/20261204_230952/final.pth`), khoá `params_ema`, kèm chuẩn hoá và g.
- sha256: `67e640741c2f0cfba53aa4d2188451daf4a0fd3bf57e444d6b43606613855d9b`
- Link tải weights: https://drive.google.com/drive/folders/1d1V3vyfhi6-ROC5U7z3yMro0T4a-FmHj?usp=drive_link
- Ảnh SR của cảnh test (`outputs/test_sr/`, bản EPSG:32649 và `native/`, dạng zip, không có trong repo vì kích thước 2 × 1.9 GB): https://drive.google.com/drive/folders/1xpWJaJtutiztMtKsiKzkV9Zbb28OsVVZ?usp=sharing
