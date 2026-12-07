# Super-resolution ×6: PlanetScope 3 m → SkySat 0.5 m (cảnh cảng biển)

Ký hiệu dùng trong code và trong README:

| Ký hiệu | Nghĩa |
|---|---|
| m1 | SwinIR-M fine-tune từ checkpoint ×3, là model nộp |
| m2 | SwinIR-S train từ đầu (biến thể #3 ở §6.3), không nộp |
| F0330 | Lượt chia lấy cảnh 30/03 làm kiểm định và train trên 3 cảnh còn lại. Tên gồm chữ "F" và tháng, ngày (MMDD) của cảnh kiểm định |
| ALL | Train trên cả 4 cảnh, không có cảnh kiểm định |
| SR' | Output của model sau bước ghép tần số thấp với bicubic (§4.4) |
| PSNR-bc | PSNR tính sau khi hiệu chỉnh độ sáng tuyến tính theo từng band (§5) |

## 1. Tổng quan

- Pipeline gồm chuẩn bị dữ liệu, train và inference. Input là GeoTIFF PlanetScope 3 m (4 band, UInt16), output là ảnh trên lưới 0.5 m.
- Model là SwinIR-M ([Liang et al., 2021](https://arxiv.org/abs/2108.10257); code và checkpoint gốc: https://github.com/JingyunLiang/SwinIR), khởi tạo từ checkpoint classical SR ×3 train trên DF2K. Lớp đầu vào được đổi sang 4 kênh và đầu upsample được nối thêm một tầng ×2 để thành ×6. Model được train trên các cặp LR–HR đã căn chỉnh vị trí và đưa về cùng mức độ sáng. Khi inference, phần tần số thấp của mỗi tile được lấy từ ảnh bicubic (§4.4).
- Kết quả chính: trên cảnh kiểm định 0330, model nộp không vượt bicubic.
  - PSNR-bc của SR' thấp hơn bicubic 0.074 dB, khoảng tin cậy (CI) 95 % là [−0.122, −0.024].
  - Ngưỡng "SR > bicubic" (Δ ≥ 0.1 dB và cận dưới CI > 0) được đặt trước khi đánh giá và không đạt.
  - Các biến thể đã thử nằm ở §6.3.
- Ảnh SR của cảnh test: `outputs/test_sr/port_20260120_070809_ssc10_u0001_20260120_033555_04_24bd_pss_sr.tif` (EPSG:32649, 0.5 m, UInt16, 4 band); file zip tải theo link ở §11.

## 2. Dữ liệu

- Có 5 cảnh: 4 cặp LR–HR (0330, 0727, 0802, 1002) và 1 ảnh test chỉ có LR (0120).
- Ảnh có 4 band UInt16, nodata = 0. Band thứ i của LR tương ứng với band thứ i của HR (kiểm bằng tương quan giữa các band). Tên band không có trong file; band 4 có giá trị giống band cận hồng ngoại (NIR).
- LR và HR của cùng một cặp được chụp ở hai thời điểm khác nhau. Vì vậy giữa hai ảnh có thể khác nhau về tàu đến hoặc rời cảng, sóng, phản xạ mặt trời trên mặt nước (glint) và mây.
- Cách chia kiểm định: mỗi lượt chia giữ lại một cảnh làm kiểm định và train trên 3 cảnh còn lại. Kết quả chính dùng lượt chia F0330: train trên 0727, 0802, 1002 và kiểm định trên 0330. Ảnh test chỉ dùng để chạy `run.py`, không dùng để train, chọn model hay tính số liệu.

## 3. Vấn đề dữ liệu và cách xử lý

Cách kiểm, cách xử lý và lý do của từng vấn đề nằm ở mục ghi trong cột cuối.

| # | Vấn đề | Cách xử lý | Mục |
|---|---|---|---|
| 1 | CRS khác nhau giữa các cảnh; đề bài ghi EPSG:32649 | Xử lý trên CRS gốc; chỉ file nộp được reproject sang EPSG:32649 | 3.1 |
| 2 | Pixel LR không đúng 3 m; HR không đúng 6 × LR | Ghép LR–HR theo toạ độ, HR không bị nội suy | 3.1 |
| 3 | HR lưu theo dòng, không nén; output ảnh test lớn | Chuyển HR sang dạng tiled; output BigTIFF có nén | 3.1 |
| 4 | Nodata nhiều (0330: 40 %) | Bỏ patch có < 50 % pixel dùng được; output nodata = 0 | 3.1 |
| 5 | Thay đổi theo thời gian, mây chỉ có ở một ảnh | Mask tạo độc lập với model, dùng chung cho mọi phương pháp | 3.2 |
| 6 | Lệch vị trí chung và cục bộ giữa LR và HR | Dịch chung theo cảnh, bỏ patch lệch rõ, loss chịu lệch ±3 px HR | 3.3 |
| 7 | Quan hệ độ sáng LR–HR khác theo cảnh và band | Target HR_t = (HR − b)/a theo cảnh × band | 3.4 |
| 8 | Lần fit độ sáng đầu của 1002 sai | Fit lại cả 4 cảnh trên mẫu cân bằng nước / không nước | 3.4 |
| 9 | HR band 4 bằng giá trị sàn 1 trên nhiều pixel nước | Giữ trong loss và metric; output clip ≥ 1 | 3.5 |
| 10 | Bản đồ nước / đất / tàu gán sai một phần | Chỉ dùng để cân bằng lấy mẫu và phân tích theo lớp | 3.6 |
| 11 | Thiếu metadata; cặp 0330 khớp kém nhất | Không giả định; ghi lại, không lọc | 3.7 |

**Cách đọc các hình** (`outputs/data_issues/`):
- Chỉ dùng 4 cảnh có HR, không dùng ảnh test.
- Vùng crop được chọn bằng quy tắc tự động, ghi dưới mỗi hình. Quy tắc được viết trước khi xem hình. Sau lần chạy đầu, ba chỗ được sửa vì vùng chọn ra không minh hoạ đúng vấn đề:
  - giới hạn kích thước "cỡ tàu" ở hình 2;
  - stretch riêng cho từng panel ở hàng mặt nước của hình 2;
  - khối nước ở hình 7 lấy phân vị 90 thay cho trung vị.
- HR hiển thị ở dạng (HR − b)/a. Ảnh màu dùng band 3-2-1 làm R-G-B; thứ tự này là giả định, như ở §7.
- Vòng tròn vàng đánh dấu thành phần được chọn. Thành phần lớn hơn khung thì không có vòng tròn; khi đó màu mask chỉ vùng.

### 3.1 Lưới toạ độ, CRS, định dạng file và nodata

**Quan sát:**
- CRS theo cảnh:
  - 0330: EPSG:32651;
  - 0727 và 1002: EPSG:32649;
  - 0802: EPSG:32648;
  - ảnh test: EPSG:32650.
- Pixel LR rộng 2.9998–3.0007 m và không vuông. HR đúng 0.5 m và có cùng phạm vi (bounds) với LR.
- Vì vậy số pixel HR không bằng 6 × LR. Chênh lệch (cột, hàng) là (−1, −1) ở 0330, (2, 3) ở 0727, (3, 2) ở 0802 và (−1, 2) ở 1002.
- HR không nén, lưu theo từng dòng (strip 1 dòng), mỗi file 1.7–2.6 GB. Output của ảnh test trên CRS gốc có 50383 × 20954 px × 4 band UInt16, khoảng 8.45 GB nếu không nén.
- Tỉ lệ pixel LR hợp lệ là 60.0 % (0330), 88.9 % (0727), 88.5 % (0802), 85.7 % (1002) và 63.0 % (ảnh test). Vùng nodata của LR và HR trùng nhau.

**Cách xử lý và lý do:**
- **CRS:** train, đánh giá và inference đều làm trên CRS gốc của từng cảnh. Chỉ file nộp được reproject sang EPSG:32649 (cubic, lưới khớp bội số 0.5 m). Bản CRS gốc giữ ở `outputs/test_sr/native/`.
  - Nếu reproject dữ liệu train, cả LR lẫn HR đều bị nội suy lại, nên target bị mờ.
  - Với cách này, ảnh chỉ bị nội suy một lần, ở bước cuối. Cái giá là khung ảnh nộp lớn hơn và có góc nodata (§8).
- **Lưới:**
  - Cửa sổ HR của mỗi patch được tính từ toạ độ góc patch LR cộng độ dịch chung (§3.3), làm tròn về px HR nguyên.
  - Mask và bản đồ vùng được tra theo toạ độ: mỗi pixel HR lấy giá trị của pixel LR chứa tâm của nó.
  - Lưới output dùng pixel đúng 0.5 m, gốc trùng gốc LR.
  - Nếu coi HR là đúng 6 × LR theo chỉ số pixel, vị trí trôi dần tới vài px HR ở mép xa (bằng chênh lệch số pixel ở trên). Ghép theo toạ độ giữ sai lệch trong một patch 64 px LR ≤ 0.09 px HR, và HR không phải nội suy.
- **Định dạng:**
  - HR được chuyển một lần sang GeoTIFF tiled 512, nén ZSTD; giá trị pixel và toạ độ giữ nguyên.
  - Output ghi theo khối, dạng BigTIFF, tile 512, nén ZSTD.
  - Đọc một cửa sổ 384 px từ file strip phải đọc toàn bộ các dòng chứa nó, nên lấy patch ngẫu nhiên rất chậm. Output 8.45 GB vượt giới hạn 4 GB của TIFF thường.
- **Nodata:**
  - Pixel hợp lệ là pixel có cả 4 band khác 0; pixel thiếu một phần band được coi là nodata.
  - Chỉ giữ patch có ≥ 50 % pixel dùng được (mask mã 0). Số patch giữ lại là 2496 / 4372 / 4984 / 2113 (0330 / 0727 / 0802 / 1002), sau bước lọc lệch ở §3.3.
  - Ở output, pixel nodata của LR được đặt 0 trên cả 4 band, pixel hợp lệ được clip ≥ 1. Nhờ vậy giá trị 0 chỉ mang nghĩa nodata.
  - Ngưỡng 50 % được chọn vì ngưỡng 70 % làm mất nhiều patch đất: vùng thay đổi tập trung trên đất (hình 1).

### 3.2 Thay đổi theo thời gian và mây chỉ có ở một ảnh

**Quan sát:** tính trên pixel hợp lệ (mã khác 1) của lưới LR:
- vùng thay đổi (mã 2) chiếm 6.9–21.5 %;
- mây một ảnh (mã 3) chiếm 1.5–5.9 %;
- vành giãn (mã 4) chiếm 6.5–13.6 %;
- phần dùng được là 61.7 % (0330), 79.1 % (0727), 81.8 % (0802) và 71.5 % (1002).

**Cách tạo mask:** mask được tạo trên lưới LR và không dùng model:
1. HR hạ về 3 m được làm mờ thêm cho bằng độ mờ của LR. Mức mờ của từng cặp là mức cho tương quan band-pass cao nhất.
2. Độ sáng HR được quy về LR bằng quantile mapping trên cả cảnh.
3. Sai khác LR − HR được chuẩn hoá theo độ phân tán chung và theo kết cấu có ở cả hai ảnh. Pixel có sai khác chuẩn hoá > 3 ở ít nhất một band là "thay đổi". Phép so cho phép lệch tới 1 px LR, nên mép công trình cao không bị tính là thay đổi.
4. Vùng sáng hơn hẳn ở mọi band trong đúng một ảnh, rộng ≥ 400 px LR (0.36 ha), là "mây một ảnh"; vùng này được giãn thêm 5 px LR.
5. Bước 2–4 lặp tối đa 4 lượt. Mỗi lượt fit lại quantile mapping sau khi bỏ vùng đã đánh dấu. Vùng thay đổi < 4 px LR bị bỏ. Vành 2 px LR quanh vùng thay đổi và mây là mã 4.

![](outputs/data_issues/1_mask_overview.png)

Hình 1: mã mask của 4 cảnh (lấy 1 trên 8 px LR).

![](outputs/data_issues/2_mask_examples.png)

Hình 2, mỗi hàng là LR · HR · HR có tô mã 2 / 3 / 4:
- **Hàng 1:** thành phần mã 2 lớn nhất có kích thước 3–500 px LR, nằm trên nước, và sáng hơn phân vị 99 của band 4 ở đúng một ảnh. Cảnh 0727 và 0802 được xét trước. Kết quả là một vệt sáng 209 px LR trên mặt nước, chỉ có ở HR (0727). Quan sát bằng mắt không xác định được đây là tàu.
- **Hàng 2:** thành phần mã 3 lớn nhất của 4 cảnh: mây chỉ có ở HR của 0802, 155 136 px LR. Bồn dầu bên phải sáng ở cả hai ảnh nên không bị tính là mây.
- **Hàng 3:** khối 43 × 43 px LR toàn nước có tỉ lệ mã 2 cao nhất: một khối ở 0330, 100 % là mã 2. Trên khối này LR có kết cấu đốm màu, còn HR gần như phẳng.

**Cách xử lý:**
- Loss chỉ tính trên pixel mã 0.
- Metric của bicubic và của mọi biến thể SR tính trên cùng một tập pixel mã 0.
- Patch có < 50 % pixel mã 0 bị bỏ (§3.1).

**Lý do:**
- Ở vùng thay đổi, HR không phải đáp án đúng cho LR. Ví dụ ở hàng 2, LR không có mây nên model không thể dựng lại đám mây của HR. Nếu giữ vùng này, loss phạt model vì không đoán được điều không có trong input, còn metric đo cả khác biệt thời gian chứ không chỉ chất lượng SR.
- Mask được tạo trước và không phụ thuộc kết quả SR, nên không thể vô tình chọn vùng dễ cho model. Bicubic và SR dùng cùng mask nên Δ giữa hai phương pháp không bị lệch do khác tập pixel.
- HR được làm mờ cho bằng LR trước khi so (bước 1), vì LR mờ hơn HR. Bản mask trước so trực tiếp bằng fit tuyến tính theo khối 256 px và đánh dấu gần hết đất thành các ô chữ nhật (quan sát trên overlay).
- Phép so cho phép lệch 1 px LR, vì mép bồn dầu và mái nhà cao bị xô lệch giữa hai góc chụp; tàu và mây vẫn bị mask (hình 2).

**Giới hạn:**
- Glint không có phép đo riêng; mask chỉ loại glint khi glint khác giữa hai ảnh đủ để bị tính là thay đổi.
- Thay đổi nhỏ hơn 4 px LR không được đánh dấu.
- Viền mây mỏng có thể còn sót.
- Một số mái nhà ven biển ở 0330 bị gán là mây (quan sát bằng mắt). Các pixel này vẫn bị loại khỏi metric.

### 3.3 Lệch vị trí

**Quan sát:**
- Lệch chung của cả cảnh, đo bằng phase correlation trên ảnh z-score trung bình 4 band: (−0.05, +0.15), (+0.30, +0.45), (+0.15, +0.25), (+0.50, +0.60) px LR cho 0330 / 0727 / 0802 / 1002, tức tối đa 1.8 m.
- Lệch theo ô 3 × 3 trước khi mask lớn hơn nhiều: tới 14.8 m (0802), 12.1 m (0727), 10.4 m (1002) và 3.5 m (0330).

**Cách kiểm:**
- Lệch theo ô: phase correlation trên từng ô 3 × 3 của cảnh, trước và sau mask (hình 3).
- Lệch dư theo patch: lấy 2000 patch train (lượt chia F0330). Với mỗi patch, tìm độ dịch trong ±6 px HR cho L1 nhỏ nhất giữa bicubic và HR (hình 4).

![](outputs/data_issues/3_tile_shifts.png)

Hình 3: mũi tên là lệch HR so với LR của từng ô, hướng bắc lên trên; ô không đủ pixel dùng được ghi "không đo".
- **Trước mask:** ở 0802, các ô hàng trên lệch −11 đến −15 m về phía đông. Các ô này có mây khác nhau giữa hai ảnh.
- **Sau mask và bù lệch chung:** phần lệch còn lại của mọi ô đo được ≤ 0.34 m, trừ một ô của 1002 (3.7 m).

![](outputs/data_issues/5_residual_offsets.png)

Hình 4: trong 633 patch đất, độ lệch dư (max(|u|, |v|)) phân bố như sau:
- 1.7 % ở (0, 0);
- 45.7 % ở 1–3 px HR;
- 23.1 % ở 4–5 px HR;
- 29.5 % chạm mép ±6 px HR.

Trên nước, 91.7 % patch chạm mép. Mặt nước gần như không có kết cấu nên phép tìm này không xác định được độ lệch; số trên nước không dùng để kết luận.

**Cách xử lý:**
1. **Dịch chung theo cảnh:** mọi patch của một cảnh dùng cùng độ dịch chung, làm tròn về px HR nguyên: (0, 1), (2, 3), (1, 2), (3, 4) px HR. HR không bị nội suy. Metric cũng đọc HR theo độ dịch này, như nhau cho bicubic và SR.
2. **Lọc patch lệch rõ:** mỗi patch có thêm một ước lượng lệch riêng (phase correlation trên cửa sổ 128 px LR). Patch có ước lượng tin cậy (peak-to-sidelobe ratio, PSR ≥ 15) mà lệch khỏi độ dịch chung > 1 px LR bị bỏ khỏi tập patch.

   | Cảnh | Patch trước lọc | Bị bỏ | Patch giữ lại |
   |---|---|---|---|
   | 0330 | 2855 | 12.6 % | 2496 |
   | 0727 | 5368 | 18.6 % | 4372 |
   | 0802 | 6802 | 26.7 % | 4984 |
   | 1002 | 3556 | 40.6 % | 2113 |

3. **Loss chịu lệch:** loss L1 được tính ở mọi độ dịch trong ±3 px HR và lấy giá trị nhỏ nhất. Độ dịch (0, 0) được ưu tiên khi loss tại đó không quá 5 % so với loss nhỏ nhất.

**Lý do:**
- **Độ dịch chung thay cho độ dịch theo ô hoặc theo patch:**
  - Lệch theo ô lớn trước mask trùng với vùng mây, và gần 0 sau mask (hình 3). Vì vậy phần lớn lệch theo ô là do so nhầm vùng thay đổi, không phải lệch hình học.
  - Trên ô nhiều biển hoặc nodata, phép đo cho đỉnh tại (0, 0) dù PSR cao, vì biên nodata chung của hai ảnh là cấu trúc mạnh nhất.
  - Phần lớn patch không có ước lượng tin cậy (PSR ≥ 15 ở 840 / 2855 patch của 0330).
  - Dùng các ước lượng này làm độ dịch sẽ đặt target sai chỗ; độ dịch chung đo trên cả cảnh nên ổn định hơn.
- **Lọc patch:** một patch có phép đo tin cậy mà vẫn lệch > 1 px LR (> 6 px HR) nằm ngoài khoảng ±3 px HR mà loss chịu được. Nếu giữ, model học một target lệch chỗ.
  - Trước khi áp, có một kiểm tra: nếu patch bị bỏ chủ yếu là patch có nhiều vùng thay đổi (ở ít nhất 3 cảnh, patch bị bỏ có tỉ lệ mã 0 thấp hơn ≥ 10 điểm %), thì bước lọc chỉ lặp lại việc của mask và không được áp.
  - Điều kiện đó chỉ đúng ở 1 / 4 cảnh (0802), nên bước lọc được áp ở cả 4 cảnh.
- **Loss chịu lệch ±3 px HR:** sau khi dịch chung, 45.7 % patch đất còn lệch dư 1–3 px HR (hình 4). Với L1 thường, model bị phạt dù tạo đúng chi tiết chỉ lệch 1–2 px, và ảnh mờ được lợi hơn ảnh sắc. Ưu tiên (0, 0) giữ cho loss không chọn độ dịch xa khi các độ dịch cho loss gần bằng nhau, ví dụ trên vùng phẳng.

**Giới hạn:**
- 23.1 % patch đất lệch dư 4–5 px HR và 29.5 % chạm mép ±6; các lệch này vượt khoảng ±3 của loss. Các lệch này có thể góp phần vào chỗ SR còn thua trên đất (§6.2), nhưng phần đóng góp chưa được đo.
- Lệch đo lại sau mask không phải phép kiểm độc lập, vì mask được dựng từ chính phép so LR–HR.
- Ước lượng lệch theo patch không dùng được để minh hoạ bằng ảnh. Cả hai lần chọn patch đất lệch nhiều nhất đều cho ước lượng không trùng khớp rõ khi xem biên HR chồng lên LR.

### 3.4 Độ sáng LR–HR khác theo cảnh, và lần fit đầu của 1002

**Quan sát:**
- Đường fit HR hạ về 3 m ≈ a·LR + b khác nhau theo cảnh và band:
  - a = 0.849–0.974 (0330), 0.617–0.895 (0727), 0.870–0.902 (0802), 0.439–0.679 (1002);
  - b từ −315 đến +40.
- Tên band, mức xử lý (DN, TOA hay phản xạ bề mặt) và hệ số scale không có trong file (§3.7).

**Cách kiểm:**
- Fit Theil–Sen theo cảnh và band, trên pixel mã 0.
- HR được dịch theo độ dịch chung rồi lấy trung bình theo diện tích về lưới LR.
- Mẫu gồm số pixel nước và không phải nước bằng nhau.

![](outputs/data_issues/6_radiometry_fit.png)

Hình 5: mật độ điểm (thang log) của 40 000 pixel mỗi cảnh; đường đỏ là đường fit dùng cho target.

**Cách xử lý:**
- Target train là HR_t = (HR − b)/a, tính theo cảnh và band, nên HR được đưa về mức độ sáng của LR.
- Input và target được chuẩn hoá theo thống kê của các cảnh train.
- Output ở cùng mức độ sáng với LR (hàm chuyển g = identity).

Bảng sau so độ sáng trước và sau khi đổi target: trung vị trên các patch của mỗi cảnh, tỉ số giữa độ sáng trung bình của target và của bicubic, theo band 1 / 2 / 3 / 4.

| Cảnh | Trước: HR thô / bicubic | Sau: HR_t / bicubic |
|---|---|---|
| 0330 | 0.05 / 0.34 / 0.32 / 0.09 | 0.97 / 0.99 / 1.00 / 1.01 |
| 0727 | 0.60 / 0.67 / 0.81 / 0.85 | 1.10 / 1.03 / 1.04 / 1.08 |
| 0802 | 0.84 / 0.86 / 0.75 / 0.40 | 0.98 / 1.01 / 1.02 / 1.02 |
| 1002 | 0.12 / 0.18 / 0.21 / 0.10 | 0.87 / 0.90 / 0.76 / 0.86 |

**Lý do:**
- Trước khi đổi, tỉ số HR / bicubic dao động từ 0.05 tới 0.86 tuỳ cảnh và band. Model học thẳng HR sẽ phải đoán mức độ sáng riêng của từng cảnh, nhưng LR của ảnh test không cho biết a, b của cảnh đó.
- Sau khi đổi, tỉ số nằm trong 0.76–1.10, nên model chủ yếu học chi tiết không gian. Hàm tuyến tính có hàm ngược, nên vẫn đưa được output về thang HR nếu cần.
- Phương án không chọn:
  - Histogram matching: biến đổi phi tuyến, không có hàm ngược rõ ràng.
  - Gamma: γ khác nhau nhiều giữa các cảnh, nên không có một ánh xạ chung áp được cho ảnh test.
- Metric chính PSNR-bc fit lại a, b cho từng phương pháp (§5), nên không phụ thuộc lựa chọn g.

**Lần fit đầu của 1002:**
- **Quan sát:**
  - Lần fit đầu lấy mẫu ngẫu nhiên. Ở 1002, 73.8 % pixel hợp lệ là nước, nên đường fit đi qua cụm nước: a = 0.12–0.22.
  - Một kiểm tra trong lúc train bị trượt vì một patch chiếm phần lớn loss. Sau đó toàn bộ 13 965 patch được quét lại, cho 248 patch bất thường, đều thuộc 1002: 146 / 149 patch đất, 80 / 86 patch hỗn hợp, 22 / 1878 patch nước.
  - Trên 149 patch đất 1002, HR_t sáng gấp 2.75–4.76 lần bicubic (trung bình theo band).
- **Cách xử lý:** lấy mẫu cân bằng nước / không nước khi fit, áp cho cả 4 cảnh. Sau khi fit lại, quét lại cho 0 patch bất thường.
- **Lý do:** với fit đầu, target trên đất của 1002 sáng gấp nhiều lần LR. Model sẽ phải học mức độ sáng sai thay cho chi tiết. Mẫu cân bằng không để lớp chiếm đa số quyết định đường fit.

![](outputs/data_issues/7_old_fit_1002.png)

Hình 6: patch đất bất thường của 1002 có tỉ số độ sáng trung bình cao nhất. Ba panel dùng cùng một stretch, lấy từ LR. Trên patch này, tỉ số HR_t/LR theo band là:
- 3.26–5.85 với fit đầu;
- 1.12–1.70 với fit lại.

**Giới hạn:**
- Sau khi fit lại, target vẫn tăng tương phản nhẹ: trên đất HR_t sáng hơn bicubic, tới 1.40 lần (1002 band 1); trên nước tối hơn, thấp nhất 0.775 lần (1002 band 3).
- Trên cảnh 0727 band 4, đám điểm đất nằm phía trên đường fit (quan sát bằng mắt trên hình 5).
- PSNR-bc không bị ảnh hưởng, vì HR_t là biến đổi tuyến tính của HR.

### 3.5 HR band 4 bằng giá trị sàn 1

**Quan sát:**
- Tính trên pixel dùng được thuộc vùng nước, lưới HR, HR band 4 = 1 ở 26.4 % (0330) và 22.9 % (1002); 0727 và 0802 gần 0 %.
- Tính trên mọi pixel dùng được, hai tỉ lệ này là 17.7 % và 19.4 %; mọi pixel sàn đều thuộc vùng nước.

**Cách kiểm:** đếm pixel HR band 4 = 1 trên lưới HR; mask và bản đồ vùng được tra theo toạ độ.

![](outputs/data_issues/8_hr_floor.png)

Hình 7:
- Trong các khối 256 × 256 px HR toàn nước của 0330, khối được chọn có tỉ lệ sàn ở phân vị 90: 99.9 % pixel bằng 1 (tô đỏ). Trên khối này LR band 4 có kết cấu, còn HR phẳng.
- Bên phải là histogram band 4 trên nước của 4 cảnh (thang log).

**Cách xử lý:**
- Pixel HR = 1 được giữ trong loss và metric như mọi pixel khác.
- Output được clip ≥ 1, vì 0 dành cho nodata.

**Lý do:**
- Đây là giá trị thật của ảnh 0.5 m. Mục tiêu là giống ảnh 0.5 m, nên output cũng phải ra được giá trị 1 ở đó.
- Nếu bỏ các pixel này, 26.4 % (0330) và 22.9 % (1002) mặt nước dùng được ở band 4 sẽ không được đánh giá.

**Giới hạn:**
- Trên khối như hình 7, HR là hằng số nên PSNR-bc của riêng patch đó không xác định được. Metric chính tính trên toàn cảnh nên không gặp trường hợp này.

### 3.6 Bản đồ vùng nước / đất / tàu

**Cách tạo:**
- Ngưỡng Otsu trên LR band 4 của từng cảnh, sau đó mở / đóng hình thái 3 × 3.
- Tàu là vùng sáng 3–500 px LR nằm hoàn toàn trong nước.
- Ngưỡng được chấp nhận khi η ≥ 0.5 và tỉ lệ nước trong khoảng 5–95 %. η là tỉ lệ giữa phương sai giữa hai lớp và phương sai toàn phần.
- Kết quả, theo thứ tự 0330 / 0727 / 0802 / 1002:
  - ngưỡng 992.5 / 2161.5 / 1595.5 / 1869.5;
  - η 0.80 / 0.72 / 0.80 / 0.92;
  - nước chiếm 44.3 / 28.4 / 52.7 / 73.8 % pixel hợp lệ.

![](outputs/data_issues/9_region_errors.png)

Hình 8: khối có ≥ 50 % đất mà tỉ lệ pixel "nước" thuộc thành phần nhỏ (< 10 000 px LR) cao nhất. Kết quả là một khối ở 0727, trong đó 49.7 % pixel là các thành phần nước nhỏ. Quan sát bằng mắt trên HR: các pixel này là mái tối và bóng công trình, không phải nước.

**Cách xử lý:** bản đồ vùng chỉ dùng cho hai việc:
- gán lớp patch (nước, đất, hỗn hợp) để mỗi lớp chiếm 1/3 trọng số khi lấy mẫu;
- phân tích theo lớp ở §6.2.

Bản đồ vùng không dùng trong loss hay trong metric chính.

**Lý do:**
- Ngưỡng tách riêng từng cảnh, vì band 4 khác nhau nhiều giữa các cảnh.
- Không lấy mẫu cân bằng thì patch nước chiếm 59 % ở 0802 (2947 / 4984) và 89 % ở 1002 (1878 / 2113).
- Sai lớp chỉ làm lệch trọng số lấy mẫu và số liệu theo lớp, không đổi metric chính.

**Giới hạn:**
- Mái tối, bóng và nhựa đường có thể bị gán là nước (hình 8).
- Mây trên biển có thể bị gán là đất (quan sát bằng mắt).
- Tàu lớn hơn 500 px LR hoặc chạm cầu cảng không được gán là tàu.

### 3.7 Metadata còn thiếu và cặp 0330

- **Metadata:**
  - File không ghi mức xử lý (DN, TOA hay phản xạ bề mặt), hệ số scale, giờ chụp hay tên band.
  - Band thứ i của LR được ghép với band thứ i của HR, kiểm bằng tương quan; band 4 có giá trị giống cận hồng ngoại.
  - Các thông tin này không được giả định. Mọi metric tính trên DN, có hiệu chỉnh tuyến tính theo band.
  - Cách đổi target ở §3.4 không cần biết mức xử lý.
- **Cặp 0330 khớp kém nhất:**
  - Tương quan band-pass giữa LR và HR hạ về 3 m đã làm mờ (cho bằng độ mờ của LR) là 0.554 ở 0330, so với 0.665–0.720 ở các cảnh train.
  - Vùng thay đổi chiếm 21.5 % và vành giãn 13.6 % số pixel hợp lệ, cao nhất trong 4 cảnh.
  - 0330 không bị lọc thêm, vì đây là cảnh kiểm định chính. Số liệu trên 0330 cần đọc cùng điều kiện này (§6, §8).

## 4. Phương pháp

### 4.1 Chuẩn bị dữ liệu (`scripts/run_dataset_flow.py`)

Các bước chạy theo thứ tự sau. Lý do của từng bước nằm ở §3.

1. **Chuyển HR sang dạng tiled:** GeoTIFF tile 512, nén ZSTD, giá trị pixel giữ nguyên (§3.1).
2. **Tạo bản đồ vùng** nước / đất / tàu trên LR của từng cảnh (§3.6).
3. **Tính độ dịch chung** của mỗi cảnh, rồi ước lượng lệch riêng trên từng patch để bỏ patch lệch rõ (§3.3).
4. **Fit độ sáng** a, b theo cảnh và band; target là HR_t = (HR − b)/a (§3.4).
5. **Cắt patch:**
   - Lưới patch LR 64 × 64 px, bước 32 px. Cửa sổ HR tương ứng có 384 × 384 px, đặt theo toạ độ cộng độ dịch chung.
   - Patch được giữ khi có ≥ 50 % pixel mask mã 0.
   - Mỗi patch được gán một lớp theo tỉ lệ nước trên bản đồ vùng: "nước" khi > 90 %, "đất" khi < 10 %, còn lại là "hỗn hợp".
6. **Chia lượt kiểm định:**
   - Mỗi lượt chia giữ lại một cảnh làm kiểm định. Thống kê chuẩn hoá chỉ tính trên các cảnh train của lượt đó. Input và target được chuẩn hoá thành x / s_b − μ_b, với s_b là phân vị 99.5 của pixel LR dùng được và μ_b là trung bình của x / s_b trên cùng các pixel đó.
   - Mỗi lớp nhận 1/3 tổng trọng số lấy mẫu. Ở lượt chia F0330, 11 469 patch train gồm 5569 patch nước, 3413 patch đất và 2487 patch hỗn hợp. Nếu lấy mẫu đều, patch nước sẽ chiếm 49 % số lần lấy.
7. **Cắt khối kiểm định cố định:** 16 khối 256 × 256 px LR của cảnh kiểm định, chỉ dùng để theo dõi trong lúc train.

![](outputs/data_issues/10_patch_examples.png)

Hình 9: hai patch train cho mỗi lớp (đất, hỗn hợp, nước), rút ngẫu nhiên với seed cố định từ 11 469 patch của lượt chia F0330. Mỗi cặp gồm LR 64 × 64 px (phóng ×6 bằng nearest để cùng kích thước) và target HR_t 384 × 384 px. Hai ảnh của một cặp dùng chung một stretch. Tỉ lệ nước ghi trên mỗi patch tính cả tàu.

Quan sát bằng mắt:
- **Đất (0802):** bồn dầu, mái nhà và đường trong LR là các khối mờ, có kích thước vài pixel LR. HR cho thấy mép rõ và chi tiết bên trong. Đây là phần model phải dựng lại.
- **Hỗn hợp (0727):** mép bờ và mái xanh có ở cả hai ảnh. Patch thứ hai có một dải nodata ở mép phải.
- **Nước (0727):** HR có tàu và vệt sóng sau tàu mà LR không có, hoặc có ở vị trí khác. Đây là thay đổi theo thời gian (§3.2). Các vùng này có bị mask loại hay không thì chưa đối chiếu trên hình. Mặt nước của HR có nhiễu hạt màu, còn LR thì mịn hơn.

### 4.2 Model

**Model gốc.** SwinIR ([Liang et al., 2021](https://arxiv.org/abs/2108.10257); code và checkpoint: https://github.com/JingyunLiang/SwinIR) gồm ba phần:
- **Trích đặc trưng nông:** một lớp conv 3 × 3, gọi là `conv_first`. Lớp này biến ảnh input thành 180 kênh đặc trưng.
- **Trích đặc trưng sâu:** 6 khối residual Swin Transformer (RSTB), mỗi khối có 6 lớp Swin Transformer (STL). Mỗi STL tính self-attention trong cửa sổ 8 × 8 px. Sau 6 khối có một conv, và đầu ra được cộng với đặc trưng nông (kết nối tắt).
- **Dựng ảnh độ phân giải cao (bản classical SR):**
  - conv 180 → 64 kênh, rồi LeakyReLU;
  - conv 64 → 9 × 64 kênh, rồi PixelShuffle ×3. PixelShuffle xếp mỗi nhóm 9 kênh của một pixel thành một khối 3 × 3 pixel, nên ảnh lớn gấp 3 mỗi chiều;
  - `conv_last`: conv 64 → 3 kênh, cho ảnh RGB output.

![](outputs/method/swinir_architecture_original.png)

Hình 10: kiến trúc SwinIR, lấy từ repo gốc (`figs/SwinIR_archi.png`, Apache License 2.0, xem `third_party_licenses/`).

**Checkpoint dùng để khởi tạo.** File `001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth` do tác giả SwinIR công bố:
- Bài toán: classical SR ×3, tức ảnh LR được tạo bằng cách thu nhỏ ảnh HR bằng bicubic.
- Dữ liệu: ảnh RGB tự nhiên của DF2K, gồm DIV2K (800 ảnh) và Flickr2K (2650 ảnh).
- Patch LR 64 × 64 px ("s64"), cửa sổ attention 8 × 8 ("w8"). Bản M có 180 kênh đặc trưng, 6 RSTB × 6 STL, 6 head attention.
- Theo file cấu hình train của tác giả ([KAIR, `train_swinir_sr_classical.json`](https://github.com/cszn/KAIR/blob/master/options/swinir/train_swinir_sr_classical.json)): loss L1, Adam lr 2e-4, batch 32, trọng số trung bình trượt hệ số 0.999. Model ×3 được fine-tune từ model ×2.

Dữ liệu này khác dữ liệu của bài theo ba điểm: ảnh RGB tự nhiên thay vì 4 band vệ tinh; LR tạo bằng bicubic thay vì chụp bằng cảm biến khác; tỉ lệ ×3 thay vì ×6. Vì vậy model được chỉnh như sau.

**Thay đổi cho bài này** (`satsr/archs/swinir_arch.py`; file `network_swinir.py` chép nguyên từ repo gốc):

```mermaid
flowchart LR
  IN["LR 4 band<br/>64 × 64"] --> CF["conv_first 3×3<br/>4 → 180 kênh"]
  CF --> BODY["6 RSTB + conv<br/>+ kết nối tắt"]
  BODY --> PRE["conv 180 → 64<br/>+ LeakyReLU"]
  PRE --> UP3["conv 64 → 576<br/>+ PixelShuffle ×3"]
  UP3 --> UP2["conv 64 → 256<br/>+ PixelShuffle ×2"]
  UP2 --> CL["conv_last<br/>64 → 4 kênh"]
  CL --> OUT["SR 4 band<br/>384 × 384"]
  classDef frozen fill:#d9d9d9,stroke:#555,color:#000
  classDef adapted fill:#9ecae1,stroke:#08519c,color:#000
  classDef new fill:#fdae6b,stroke:#a63603,color:#000
  class BODY,PRE,UP3 frozen
  class CF adapted
  class UP2,CL new
```

Màu trong sơ đồ: xám là lớp lấy nguyên từ checkpoint và đóng băng khi train; xanh là lớp khởi tạo từ checkpoint nhưng đổi số kênh và được train; cam là lớp mới và được train.

1. **`conv_first` (xanh):**
   - Ở model gốc, lớp này nhận 3 kênh RGB, trọng số có kích thước 180 × 3 × 3 × 3. Ảnh của bài có 4 band, nên trọng số cần kích thước 180 × 4 × 3 × 3 và không nạp thẳng được.
   - Kernel của mỗi band mới được đặt bằng trung bình 3 kernel R, G, B, nhân 3/4. Với cách này, khi 4 band có cùng giá trị (một ảnh xám), tổng đáp ứng của 4 kernel mới bằng tổng đáp ứng của 3 kernel RGB gốc với ảnh xám đó.
   - Nhờ vậy phần body đã train sẵn nhận đặc trưng cùng thang giá trị như lúc train trên DF2K, thay vì nhận đặc trưng ngẫu nhiên.
2. **Đầu ×6 (xám + cam):**
   - Checkpoint chỉ có tầng ×3. Tầng conv + PixelShuffle ×3 được giữ nguyên.
   - Sau đó nối thêm một tầng mới: conv 64 → 256 kênh, rồi PixelShuffle ×2. Tổng tỉ lệ là 3 × 2 = 6.
   - Conv mới được khởi tạo ngẫu nhiên (Kaiming normal) nhân 0.1, bias 0, để lúc đầu tầng mới chỉ làm thay đổi nhỏ.
   - Cách khác là bỏ tầng ×3 và dựng một tầng ×6 mới hoàn toàn. Cách này không dùng được phần dựng ảnh đã train sẵn.
3. **`conv_last` (cam):** ở model gốc, lớp này ra 3 kênh RGB; bài này cần 4 band, nên kích thước trọng số khác. Vì vậy lớp được khởi tạo mới (khởi tạo mặc định của PyTorch) và được train.

Số tham số được train là 156 680: `conv_first` 6660, conv ×2 mới 147 712, `conv_last` 2308. Các lớp còn lại giữ nguyên trọng số của checkpoint.

### 4.3 Train

Model nộp được train như sau.

- **Số bước và batch:**
  - Train 2500 bước cập nhật trọng số; mỗi bước dùng 8 patch.
  - GPU 8 GB không chứa đủ 8 patch một lần, nên mỗi bước chạy 2 lượt × 4 patch và cộng dồn gradient trước khi cập nhật. Kết quả tương đương batch 8.
- **Phần được train:** chỉ 3 lớp cam / xanh ở §4.2 được cập nhật, trong suốt quá trình train. Body và tầng ×3 bị đóng băng.
  - Trong một lần train dài hơn có mở body (biến thể #1 ở §6.3), điểm kiểm định tăng tới iter 2500 rồi giảm dưới bicubic.
  - Số 2500 bước lấy từ điểm cao nhất của lần train đó. Vì vậy số liệu trên F0330 có thể cao hơn kết quả trên một cảnh mới.
- **Optimizer:** Adam (β = 0.9, 0.99), lr bắt đầu 2e-4 rồi giảm theo đường cosine về 0 ở bước cuối.
- **Tính toán:** lượt forward trên GPU dùng số thực 16 bit dạng bfloat16 (bf16) để nhanh hơn và tốn ít bộ nhớ hơn; loss và trọng số giữ ở float32.
- **Trọng số trung bình trượt (EMA):** ngoài trọng số đang train, một bản trung bình được cập nhật sau mỗi bước theo w_ema ← 0.999 · w_ema + 0.001 · w. Bản này dao động ít hơn giữa các bước. Đánh giá và file nộp đều dùng bản EMA ở bước cuối; checkpoint không được chọn theo điểm kiểm định.
- **Loss:**
  - L1 giữa output và target HR_t, cả hai ở dạng đã chuẩn hoá, chỉ tính trên pixel mask mã 0.
  - Loss được tính ở mọi độ dịch trong ±3 px HR và lấy giá trị nhỏ nhất; ưu tiên độ dịch (0, 0) khi loss tại đó không quá 5 % so với loss nhỏ nhất (§3.3).
- **Augment:** mỗi patch được xoay 0 / 90 / 180 / 270° và có thể lật ngang (8 tổ hợp). Phép biến đổi áp như nhau cho LR, HR và mask.

### 4.4 Inference (`run.py`)

1. **Chia tile:** ảnh LR được chia thành tile 128 × 128 px, hai tile cạnh nhau chồng nhau 16 px. Model chạy trên từng tile.
2. **Ghép tần số thấp với bicubic** trên từng tile, theo công thức SR' = SR + L(bicubic − SR):
   - L là phép lọc lấy phần tần số thấp: lấy trung bình theo ô 6 × 6 px HR (tức một pixel LR), làm mịn bằng Gaussian σ = 2.5 px LR, rồi phóng bicubic ×6 về lưới HR.
   - Kết quả: phần tần số thấp (mức độ sáng, cấu trúc lớn) của SR' lấy từ bicubic, còn phần tần số cao (chi tiết nhỏ) lấy từ model.
   - σ = 2.5 px LR là độ mờ thêm lớn nhất của LR so với HR, đo trên 3 cảnh train (§3.2, bước 1 của mask).
   - Lý do: SwinIR classical không cộng ảnh LR phóng to vào output, nên model phải tự dựng lại mức độ sáng. Trên nước, model nâng band 4 khoảng +226 DN (§6.1). Bước ghép thay phần này bằng tần số thấp của bicubic; điều kiện giữ bước ghép được đặt trước khi chạy (§6.3, #4).
3. **Ghép tile:** trong vùng chồng, trọng số của mỗi tile tăng tuyến tính từ mép vào trong, nên không có đường nối giữa các tile.
4. **Ghi file:**
   - Áp hàm chuyển độ sáng g. Với model nộp, g = identity, tức output giữ mức độ sáng của LR.
   - Làm tròn, clip về [1, 65535], đặt nodata = 0 ở pixel nodata của LR.
   - Ghi bản CRS gốc trước, rồi reproject sang EPSG:32649 (§3.1).

## 5. Metrics và cách đánh giá

**Metric chính: PSNR-bc, lấy trung bình 4 band.** Ngưỡng "SR > bicubic" và mọi so sánh giữa các biến thể ở §6.3 chỉ dựa trên metric này. SSIM, cPSNR và PSNR thô ở §6.1 là metric phụ: chỉ để tham khảo, không dùng cho ngưỡng. SSIM được tính trên output đã hiệu chỉnh độ sáng (cùng a, b như PSNR-bc).

**Vùng chấm:**
- Toàn cảnh 0330, chỉ ở pixel có mask mã 0, HR hợp lệ và SR hợp lệ: 115 485 083 pixel. Mọi phương pháp dùng cùng một mask.
- HR được dịch theo độ dịch chung của cảnh (+D px HR). Giá trị tính trên DN sau g (identity).

**PSNR-bc** (PSNR sau hiệu chỉnh độ sáng):
- Lý do dùng: LR và HR chụp bằng hai cảm biến khác nhau, nên độ sáng lệch nhau theo cảnh và theo band (§3.4). Từ LR, model không biết được độ lệch này. PSNR thô vẫn trừ điểm phần lệch đó, nên không cho biết model dựng chi tiết tốt hay kém.
- Cách tính, cho từng band và từng phương pháp (bicubic, SR, SR'):
  1. Fit HR ≈ a · output + b bằng bình phương tối thiểu, trên mọi pixel được chấm của cả cảnh.
  2. MSE_bc là trung bình của (HR − a · output − b)².
  3. PSNR-bc = 10 · log10(R_b² / MSE_bc). R_b là phân vị 99.9 của HR trên 3 cảnh train, lần lượt 5458 / 6145 / 6727 / 7073 DN cho 4 band.
- Ý nghĩa:
  - Phần sai còn lại sau khi bỏ hệ số nhân a và hằng số cộng b là sai về không gian: cạnh, chi tiết, vị trí. Một output chỉ lệch độ sáng tuyến tính so với HR vẫn có PSNR-bc như output đúng.
  - Mỗi phương pháp được fit a, b riêng, nên lựa chọn g không ảnh hưởng tới kết quả.
  - PSNR-bc cao khi output và HR tăng giảm cùng nhau theo từng pixel, tức hệ số tương quan ρ giữa hai ảnh cao.

**Ngưỡng "SR > bicubic":** Δ PSNR-bc (trung bình 4 band) ≥ 0.1 dB và cận dưới CI 95 % > 0. Δ dương nghĩa là SR cao hơn bicubic. CI tính bằng block bootstrap: cảnh được chia thành 89 khối 256 px LR, các khối được rút lại có hoàn lại 1000 lần.

**Kiểm pipeline:** chạy bicubic qua cùng đường xử lý của SR cho ra đúng metric của bicubic tính trực tiếp.

## 6. Kết quả

### 6.1 Bảng chính

Model F0330, chấm trên toàn cảnh 0330, g identity. Mọi metric dùng HR đã dịch +D, trừ cPSNR.

TB là trung bình 4 band. cPSNR làm theo cách tính của cuộc thi PROBA-V ([Märtens et al., 2019](https://arxiv.org/abs/1907.01821)): với mỗi độ dịch trong ±3 px HR, trừ chênh lệch độ sáng trung bình (HR − output) theo từng band rồi tính PSNR, sau đó lấy độ dịch cho PSNR trung bình 4 band cao nhất. Khác bản gốc ở hai điểm: một độ dịch chung cho 4 band, và HR chưa dịch +D vì cPSNR tự dò độ dịch. Với bicubic, PSNR gần như không đổi khi dịch trong ±3 px vì ảnh bicubic mờ, nên độ dịch mà cPSNR chọn cho bicubic không cho biết vị trí thật của ảnh. PSNR thô không hiệu chỉnh độ sáng.

| Phương pháp | PSNR-bc b1 / b2 / b3 / b4 | PSNR-bc TB | Δ so với bicubic [CI 95 %] | SSIM TB | cPSNR TB | PSNR thô TB |
|---|---|---|---|---|---|---|
| Bicubic | 32.96 / 31.92 / 31.29 / 30.93 | 31.78 | — | 0.862 | 31.85 | 26.16 |
| SR thô (không ghép) | 32.87 / 32.08 / 30.94 / 29.90 | 31.45 | −0.323 [−0.43, −0.22] | 0.894 | 31.16 | 25.29 |
| SR' nộp (ghép tần số thấp) | 32.88 / 31.85 / 31.17 / 30.91 | 31.70 | −0.074 [−0.122, −0.024] | 0.865 | 31.72 | 26.12 |

- SR' thấp hơn bicubic 0.074 dB và CI không chứa 0.
- SR thô có SSIM cao hơn bicubic (0.894 so với 0.862), chủ yếu ở b1 trên nước, nhưng PSNR-bc thấp hơn. Trên nước, mức NIR của SR thô cao hơn khoảng +226 DN.
- Bước ghép tần số thấp tăng PSNR-bc 0.249 dB so với SR thô, CI [+0.146, +0.355]. Điều kiện giữ bước này được đặt trước khi chạy.

### 6.2 Phân tích theo lớp và theo tần số

Các phân tích này dùng để tìm chỗ SR' còn thua, không thay cho metric chính ở §6.1.

- **Theo lớp** (mỗi lớp fit tuyến tính riêng, số theo band 1 / 2 / 3 / 4):
  - SR' gần bằng bicubic: trên nước −0.06 / −0.05 / −0.16 / −0.08 dB, trên đất −0.04 / +0.02 / −0.03 / −0.00 dB.
  - SR thô cao hơn bicubic trên nước ở b1 và b3 (+1.3 / +0.9 dB). Phần chênh này nằm ở tần số thấp (mức độ sáng và cấu trúc lớn học từ target), không nằm ở chi tiết tần số cao. Bước ghép thay phần này bằng tần số thấp của bicubic nên SR' không còn chênh lệch đó.
- **Theo tần số** (sai số sau hiệu chỉnh tuyến tính, tách bằng cùng phép lọc L ở §4.4):
  - Phần SR' còn thua nằm ở tần số cao trên đất: MSE tần số cao của SR' cao hơn bicubic +2.8 / +2.4 / +4.0 / +1.5 %.
  - Trên nước, MSE tần số cao của SR' thấp hơn bicubic (−12 / −3 / −1 / −2 %).
- **Khối kiểm định trong lúc train:** 16 khối dùng khi train (89 % là nước) cho SR thô +0.30 dB so với bicubic, còn toàn cảnh (67 % là nước) cho −0.32 dB. Hai vùng đo khác nhau chủ yếu ở tỉ lệ nước và đất, nên điểm kiểm định trong lúc train không đại diện cho toàn cảnh.

### 6.3 Các biến thể đã thử trên cảnh kiểm định 0330 (theo thứ tự thời gian)

| # | Biến thể | Điều kiện đặt trước khi chạy | Kết quả (Δ PSNR-bc so với bicubic, dB) | Quyết định |
|---|---|---|---|---|
| 1 | SwinIR-M pretrained, 50k iter, mở body sau 5k iter | Dừng khi điểm kiểm định giảm > 0.2 dB | Cao nhất +0.30 ở iter 2500, giảm còn −1.19 ở iter 22.5k | Dừng; các lần sau dùng 2500 iter |
| 2 | SwinIR-M pretrained, 2500 iter, body đóng băng | Ngưỡng SR > bicubic | −0.323 [−0.43, −0.22] | Không đạt |
| 3 | SwinIR-S train từ đầu, 100k iter | Như #1 | Lỗi giống #1, band NIR thấp hơn bicubic ngay từ đầu | Dừng ở khoảng 61.6k iter |
| 4 | #2 + ghép tần số thấp | Giữ nếu cận dưới CI của Δ(SR' − SR) > 0 | +0.249 [+0.146, +0.355] so với SR thô; −0.074 [−0.122, −0.024] so với bicubic | Giữ bước ghép; ngưỡng SR > bicubic không đạt |
| 5 | #4 nhưng bỏ patch nước khỏi lấy mẫu | Δ ≥ 0.1 với CI hiệu chỉnh cho k = 3; Δ trên nước ≥ −0.1; MSE tần số cao trên nước ≤ 1.1 lần bicubic | −0.153 [−0.217, −0.087]; Δ trên nước −0.17 | Không đạt; không dùng |
| 6 | Công thức #4 train trên cả 4 cặp (ALL), 5000 iter | Trên từng cảnh train, ALL ≥ F0330 − 0.1; trên 0330, ALL > bicubic | 0727, 0802, 1002 đạt; 0330 −0.093 | Không đạt điều kiện trên 0330, nên model nộp là model F0330 |

- Số iter 2500, quyết định giữ bước ghép và cách lấy mẫu đều được chọn dựa trên 0330, nên số liệu F0330 có thể cao hơn kết quả trên một cảnh mới.
- Ba biến thể #2, #4, #5 được so với ngưỡng; CI trong bảng là CI 95 % chưa hiệu chỉnh cho k = 3. Cả ba có Δ âm nên không đạt dù có hiệu chỉnh hay không.
- Các cảnh 0727, 0802, 1002 đã dùng để train model nộp, nên kết quả trên các cảnh này không dùng để đánh giá khả năng tổng quát.

## 7. Ảnh so sánh (`outputs/samples/`)

Các crop được chọn theo quy tắc đặt trước khi có kết quả SR; toạ độ ở `outputs/samples/crops.csv`. Mỗi crop 256 × 256 px HR (128 m) trên cảnh 0330, gồm 4 panel từ trái sang phải: LR 3 m (phóng ×6 bằng nearest) · Bicubic · ảnh SR · HR 0.5 m. "Ảnh SR" trong mục này là output của model F0330 sau bước ghép tần số thấp với bicubic (§4.4), tức đúng dạng output nộp.

Ảnh đầy đủ:
- Các crop được cắt từ ảnh SR toàn cảnh 0330 (g identity, CRS gốc): `runs/sr_eval/lfa_20261205_124735/sr/port_20250330_062546_ssc10_u0001_20250330_025820_23_250d_identity_sr_native.tif` (562 MB). Thư mục `runs/` không lên git; file này tạo lại bằng bước 4 ở §10.
- Ảnh SR toàn cảnh của ảnh test nằm ở `outputs/test_sr/` (bản EPSG:32649) và `outputs/test_sr/native/` (CRS gốc); không lên git, link tải ở §11.

Cách hiển thị:
- HR hiển thị ở dạng (HR − b)/a để cùng mức độ sáng với LR.
- 4 panel của mỗi ảnh dùng chung một stretch p2–p98 tính trên cả 4 panel; stretch chỉ ảnh hưởng hiển thị. Quy tắc ban đầu lấy stretch từ HR, nhưng trên mặt nước HR chỉ dao động vài DN nên các panel khác bị bão hoà, vì vậy đã đổi sang stretch chung.
- Ảnh màu dùng band 3-2-1 làm R-G-B. Thứ tự này là giả định, vì tên band chưa được xác nhận.

Δ dưới mỗi ảnh là PSNR-bc của ảnh SR trừ PSNR-bc của bicubic, tính riêng trên crop đó.

### 7.1 Tàu

![](outputs/samples/1_ship_rgb.png)

- Quy tắc chọn: tàu lớn nhất, nằm trong vùng không đổi.
- Δ PSNR-bc: +0.93 dB.
- Nhận xét: vật thể sáng và cầu nối. Mép trong ảnh SR gọn hơn bicubic và hình khối gần HR hơn. Ảnh SR không dựng lại cấu trúc bên trong vật thể mà HR thấy được, vì ở tỉ lệ ×6 LR không chứa đủ thông tin cho các chi tiết này.

### 7.2 Đất

![](outputs/samples/2_land_rgb.png)

- Quy tắc chọn: vùng đất có năng lượng gradient HR cao nhất.
- Δ PSNR-bc: −0.22 dB.
- Nhận xét: bề mặt nhiều kết cấu nhỏ. Ảnh SR tăng tương phản các mảng, nhưng vị trí mảng không trùng với các đốm trong HR nên bị trừ điểm. Đây là kiểu lỗi chính của model (tần số cao trên đất, §6.2).

### 7.3 Nước

![](outputs/samples/3_water_rgb.png)

- Quy tắc chọn: vùng nước có năng lượng gradient ở mức trung vị.
- Δ PSNR-bc: +0.00 dB.
- Nhận xét: HR gần như phẳng (band 4 phần lớn ở giá trị sàn 1). LR và bicubic mang kết cấu nhiễu của LR. Ảnh SR giữ kết cấu này và thêm một lưới sọc mảnh, đều; đây là artifact bàn cờ của tầng PixelShuffle mới, thấy rõ hơn ở bản band 4. Biên độ nhỏ nên điểm gần bằng bicubic.

### 7.4 Crop có Δ âm nhất

![](outputs/samples/4_failure_rgb.png)

- Quy tắc chọn: crop có Δ âm nhất. Crop này chọn theo điểm của ảnh SR, chỉ để minh hoạ hạn chế.
- Δ PSNR-bc: −0.59 dB.
- Nhận xét: mép cầu cảng. Ảnh SR cho mép sắc hơn, nhưng vị trí mép và vật trên cầu khác HR (lệch cục bộ còn lại hoặc thay đổi theo thời gian). Khi vị trí lệch, ảnh sắc bị trừ điểm nhiều hơn ảnh mờ.

Bản band 4 (ảnh xám) của mỗi crop: `outputs/samples/<id>_<rule>_b4.png`.

## 8. Hạn chế

- Trên 0330, SR' không vượt bicubic theo PSNR-bc. Các điểm đã đo được:
  - chi tiết tần số cao model tạo ra trên đất không trùng với chi tiết trong HR (§6.2, §7.2);
  - cặp 0330 có nhiều lệch cục bộ và thay đổi theo thời gian nhất trong 4 cặp (§3.7);
  - SwinIR classical không cộng trực tiếp ảnh LR phóng to vào output, nên model phải tự tạo lại mức độ sáng. Bước ghép tần số thấp thay phần này bằng tần số thấp của bicubic (§4.4).
- Chỉ có một cảnh kiểm định. Các lựa chọn đều dựa trên 0330 và chưa có kiểm định độc lập.
- Lưới 0.5 m không đồng nghĩa với độ phân giải hiệu dụng 0.5 m.
- Trên vùng phẳng như mặt nước, output có lưới sọc đều từ tầng PixelShuffle mới (chỉ train 2500 iter, body đóng băng). Biên độ nhỏ nhưng thấy được khi tăng tương phản (§7.3).
- Ảnh test được reproject (cubic) từ EPSG:32650 sang EPSG:32649 nên bị nội suy thêm một lần. Khung ảnh nộp cũng lớn hơn và có góc nodata. Bản CRS gốc giữ ở `outputs/test_sr/native/`.
- Bản đồ vùng nước, đất, tàu chỉ là xấp xỉ (§3.6).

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

- Input: mọi file `*.tif` trong `--input`, ảnh PlanetScope 4 band UInt16. Chương trình dừng nếu file không đúng định dạng này.
- Mỗi `<stem>.tif` cho ra `<output>/<stem>_sr.tif` (EPSG:32649) và `<output>/native/<stem>_sr_native.tif` (CRS gốc).
- Ảnh test (output 50383 × 20954 px) chạy khoảng 10 phút, chưa tính reproject, trên RTX 4060 Laptop 8 GB (bf16). Trên CPU vẫn chạy được (float32) nhưng chậm hơn nhiều, và giá trị pixel có thể khác bản nộp một lượng rất nhỏ.
- Ảnh SR của cảnh test đã chạy sẵn có trong file zip ở §11 để đối chiếu.

## 10. Train lại

Dữ liệu và checkpoint SwinIR ×3 đặt ở thư mục cha của repo: `../data/raw/` (`planet_3m/`, `skysat_0.5m/`) và `../SwinIR/model_zoo/swinir/001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth`. Các đường dẫn được tính tương đối theo vị trí repo trong `satsr/data/config/general_configs.py` (`CODE_ROOT`, `PROJECT_ROOT`). `run.py` chỉ cần repo và weights.

Tải checkpoint ×3: `mkdir -p ../SwinIR/model_zoo/swinir && wget -P ../SwinIR/model_zoo/swinir https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth`

```bash
# 1. Mask vùng thay đổi / mây (k = 3) -> data/interim/masks_v21/
python scripts/masks/make_masks.py --folder ../data/raw --out ../data/interim/masks_v21 --k 3
# 2. Chuẩn bị dữ liệu (tiled, bản đồ vùng, độ dịch, fit độ sáng, patch, lượt chia, khối kiểm định) + bicubic baseline
python -m scripts.run_dataset_flow --evaluate
# 3. Train F0330 (khoảng 25 phút, RTX 4060 Laptop 8 GB)
python train.py --model m1 --fold F0330 --iters 2500 --micro-batch 4 --freeze-iters 2500
# 4. Đánh giá và kiểm ngưỡng SR > bicubic, có ghép tần số thấp như run.py (bỏ --lfa để chấm SR thô)
python evaluate.py --weights runs/m1_f0330/<run_id>/final.pth --lfa --reference <bicubic run id>
# 5. (Tuỳ chọn) model 4 cặp, khoảng 50 phút
python train.py --model m1 --fold ALL --iters 5000 --micro-batch 4 --freeze-iters 5000
# 6. Ảnh so sánh outputs/samples/ (crop chọn theo quy tắc, dùng SR native của bước 4)
python -m scripts.make_samples --sr runs/sr_eval/<run id bước 4>/sr/<stem 0330>_identity_sr_native.tif
# 7. Đóng gói weights cho run.py
cp runs/m1_f0330/<run_id>/final.pth weights/swinir-m_x6_v1_06-12.pth
```

`--drop-water` của `train.py` đặt trọng số lấy mẫu của patch nước bằng 0 (biến thể #5 ở §6.3).

### Đánh giá (`evaluate.py`)

| Tham số | Ý nghĩa |
|---|---|
| (không có `--weights`) | Chấm bicubic trên cảnh kiểm định của cả 4 lượt chia (hoặc các lượt trong `--folds`); kết quả ở `runs/bicubic_baseline/<run id>/` |
| `--weights <file.pth>` | Chấm model đã train, chỉ trên cảnh kiểm định của lượt chia đã train model đó; kết quả ở `runs/sr_eval/<run id>/` |
| `--lfa` | Ghép tần số thấp với bicubic trên mỗi tile, giống `run.py` (chỉ dùng với `--weights`) |
| `--params` | Dùng trọng số train trực tiếp thay cho trọng số EMA (mặc định) |
| `--reference <run id>` | Run bicubic trong `runs/bicubic_baseline/` để kiểm "SR > bicubic": Δ PSNR-bc và CI 95 % block bootstrap trên cùng các khối, cùng mask |
| `--folds F0330 ...` | Chọn lượt chia khi chấm bicubic |
| `--run-id <tên>` | Tên thư mục run (mặc định là timestamp) |

Mỗi run ghi các file sau:
- `metrics.csv`: mỗi dòng là một metric × band × có hoặc không dịch HR, kèm cách tính, mask và R_b.
- `log.json`: R_b, độ dịch chung, g và kết quả so với bicubic.
- `blocks_<fold>_<g>.npz`: thống kê theo khối, dùng cho bootstrap.
- `sr/`: ảnh SR bản CRS gốc.

Lệnh ra số liệu của §6.1:

```bash
python evaluate.py --folds F0330 --run-id bicubic_f0330                       # bicubic
python evaluate.py --weights weights/swinir-m_x6_v1_06-12.pth --lfa --reference bicubic_f0330   # SR' nộp
```

Checkpoint khởi tạo: SwinIR `001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth` (sha256 `6eca3aee…09c7`).

## 11. Trọng số

- File: `weights/swinir-m_x6_v1_06-12.pth`, là model F0330 sau 2500 iter. File lưu trọng số EMA (khoá `params_ema`), kèm tham số chuẩn hoá và g.
- sha256: `67e640741c2f0cfba53aa4d2188451daf4a0fd3bf57e444d6b43606613855d9b`
- Link tải weights: https://drive.google.com/drive/folders/1d1V3vyfhi6-ROC5U7z3yMro0T4a-FmHj?usp=drive_link
- Ảnh SR của cảnh test (`outputs/test_sr/`, bản EPSG:32649 và `native/`, dạng zip, 2 × 1.9 GB nên không đưa vào repo): https://drive.google.com/drive/folders/1xpWJaJtutiztMtKsiKzkV9Zbb28OsVVZ?usp=sharing
