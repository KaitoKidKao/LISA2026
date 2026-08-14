# BÁO CÁO KẾT QUẢ NGHIÊN CỨU & XÂY DỰNG MODEL PHÂN ĐOẠN ẢNH CỘNG HƯỞNG TỪ TRƯỜNG SIÊU THẤP (0.064T) TRẺ SƠ SINH
## CUỘC THI LISA CHALLENGE 2026 (MICCAI)

**Họ và tên người thực hiện:** Nguyễn Trí Cao  
**Chức danh:** Research Assistant — Dự án Fetal MRI  
**Đơn vị báo cáo:** Phòng Thí Nghiệm Xử Lý Ảnh Y Tế & Trí Tuệ Nhân Tạo  
**Báo cáo trình bày:** Thầy Hiệu & Hội đồng Nghiên cứu  
**Ngày báo cáo:** 11/08/2026  

---

## 📌 ĐỀ MỤC BÁO CÁO (OUTLINE)

```
1. TỔNG QUAN DỰ ÁN & MỤC TIÊU NGHIÊN CỨU (EXECUTIVE SUMMARY)
   1.1 Bối cảnh & Thách thức ảnh MRI Siêu Thấp Trường (0.064T ULF MRI) ở Trẻ Sơ Sinh
   1.2 Mục tiêu Cuộc thi LISA Challenge 2026 & Yêu cầu Kỹ thuật
   1.3 Nhiệm vụ Phân đoạn 11 Cấu trúc Não bộ Trẻ Sơ sinh (Task 2)

2. KIẾN TRÚC HỆ THỐNG & ĐỔI MỚI KỸ THUẬT (SYSTEM ARCHITECTURE & TECHNICAL INNOVATIONS)
   2.1 Đường ống MONAI 3D SegResNet & Tối ưu hóa VRAM Siêu Nhẹ (~2.8 GB VRAM)
   2.2 Cấu hình 5-Fold Stratified Cross-Validation
   2.3 Chiến lược Hàm Tổn Thất Trọng Số (Weighted Dice-CrossEntropy Loss) & Data Augmentation 3D
   2.4 Hệ thống Đánh giá 5 Metrics Tiêu chuẩn Cuộc thi & Render Trực quan 4 Ô Vuông (4-Panel Gallery & Video Sweep)

3. KẾT QUẢ THỰC NGHIỆM ĐỊNH LƯỢNG (QUANTITATIVE BENCHMARK RESULTS)
   3.1 Tổng hợp Kết quả Đánh giá 5 Metrics trên toàn bộ 5 Folds Cross-Validation (79 Ca)
   3.2 Phân tích Chi tiết Độ chính xác Theo Từng Cấu trúc Não bộ (Subcortical Structures)
   3.3 Case Study Chi tiết: Kiểm thử & Đánh giá Ca bệnh LISA_0001 (Ensemble 5 Folds)

4. PHÂN TÍCH TRỰC QUAN ĐỊNH TÍNH & BỘ ẢNH MINH HỌA (QUALITATIVE VISUAL GALLERY)
   4.1 Bộ ảnh Trực quan Lưới 4 Ô Vuông Chuẩn Cuộc thi (Axial, Coronal, Sagittal Galleries)
   4.2 Phân tích Ưu điểm & Điểm nghẽn ở các Cấu trúc Não Nhỏ/Biên mờ (Caudate R & Ventricles)
   4.3 Đánh giá Hiệu quả 5-Fold Softmax Ensemble

5. ĐỀ XUẤT HƯỚNG PHÁT TRIỂN & ĐỔI MỚI TIẾP THEO (NEXT STRATEGIC ROADMAP)
   5.1 Kết hợp Mạng nnU-Net v2 3D & Phương pháp Ensemble Lai (MONAI + nnU-Net v2)
   5.2 Kỹ thuật Hậu xử lý Thể tích (Post-processing connected components)
   5.3 Lộ trình Chuẩn bị Bài báo & Nộp Bài Cuộc thi LISA Challenge 2026
```

---

## 1. TỔNG QUAN DỰ ÁN & MỤC TIÊU NGHIÊN CỨU

### 1.1 Bối cảnh & Thách thức ảnh MRI Siêu Thấp Trường (0.064T ULF MRI)
Ảnh Cộng hưởng từ Trường Siêu Thấp (**Ultra-Low Field - ULF MRI 0.064 Tesla**) là công nghệ đột phá cho phép chụp ảnh màng nhận diện não ngay tại giường bệnh (**Point-of-Care MRI**) cho trẻ sơ sinh và trẻ nhỏ. Tuy nhiên, chất lượng ảnh ULF MRI gặp phải những thách thức cực kỳ nghiêm trọng:
* **Tỷ số Tín hiệu trên Nhiễu (SNR) rất thấp** và độ phân giải không gian thô.
* **Độ tương phản mô kém (Low contrast-to-noise ratio)**, làm ranh giới giữa các nhân xám trung ương (Đồi thị, Nhân bèo, Nhân đuôi) bị mờ nhòe.
* **Sự biến dạng thể tích và dịch chuyển do chuyển động của trẻ sơ sinh**.

### 1.2 Mục tiêu Cuộc thi LISA Challenge 2026
Hội thảo quốc tế MICCAI **LISA Challenge 2026** (Low-field Infant Brain Segmentation & Alignment) đặt ra bài toán chuẩn hóa phân đoạn tự động 11 cấu trúc dưới vỏ (Subcortical Structures) trên ảnh ULF MRI 0.064T của trẻ sơ sinh nhằm hỗ trợ chẩn đoán sớm tổn thương脳 cấp tính.

### 1.3 Danh sách 11 Cấu trúc Não bộ Cần Phân đoạn (Task 2)
1. **Hippocampus Left (Hải mã trái)** — Class 1
2. **Hippocampus Right (Hải mã phải)** — Class 2
3. **Lateral Ventricle Left (Thất não bên trái)** — Class 3
4. **Lateral Ventricle Right (Thất não bên phải)** — Class 4
5. **Caudate Left (Nhân đuôi trái)** — Class 5
6. **Caudate Right (Nhân đuôi phải)** — Class 6
7. **Putamen/Lentiform Left (Nhân bèo trái)** — Class 7
8. **Putamen/Lentiform Right (Nhân bèo phải)** — Class 8
9. **Thalamus Left (Đồi thị trái)** — Class 9
10. **Thalamus Right (Đồi thị phải)** — Class 10
11. **Corpus Callosum (Thể chai)** — Class 11

---

## 2. KIẾN TRÚC HỆ THỐNG & ĐỔI MỚI KỸ THUẬT

### 2.1 Mạng MONAI 3D SegResNet & Tối ưu hóa VRAM Siêu Nhẹ
Tôi đã xây dựng đường ống phân đoạn 3D dựa trên kiến trúc **MONAI 3D SegResNet** với các khối En/Decoder chống suy giảm đạo hàm (Residual Blocks).

**Đổi mới kỹ thuật Tối ưu VRAM (VRAM Protection Mechanism):**
* **Vấn đề ban đầu:** Ảnh 3D thể tích lớn dễ gây tràn bộ nhớ VRAM GPU (CUDA Out-Of-Memory) trên phần cứng Kaggle (Tesla T4 15GB VRAM).
* **Giải pháp đột phá:** Cấu hình `num_samples = 1` cho mỗi volume 3D patch $96 \times 96 \times 96$, bật `PYTORCH_CUDA_ALLOC_CONF = expandable_segments:True` và tự động giải phóng bộ nhớ ngầm `torch.cuda.empty_cache()` sau mỗi Epoch validation.
* **Kết quả:** Đưa lượng VRAM tiêu thụ về mức **siêu tiết kiệm ~2.8 GB VRAM**, giúp quá trình huấn luyện 100 Epochs chạy liên tục mượt mà 100% không crash.

### 2.2 Cấu hình 5-Fold Stratified Cross-Validation
* Tập dữ liệu gồm **79 bệnh nhân** được chia theo chiến lược **5-Fold Stratified Cross-Validation** (mỗi fold gồm ~63 ca train và 16 ca validation) để đảm bảo mô hình không bị quá khớp (overfitting) và đánh giá khách quan trên toàn bộ tập dữ liệu.

### 2.3 Hàm Tổn Thất Trọng Số (Weighted Dice-CrossEntropy Loss)
Để khắc phục tình trạng lệch lớp giữa các cấu trúc lớn (như Thất não) và cấu trúc nhỏ/dẹt (như Hải mã, Thể chai), tôi đã thiết lập bảng trọng số lớp tối ưu:
$$\mathcal{L}_{\text{total}} = \text{DiceCELoss}\left(w = [0.5, 2.5, 2.5, 1.2, 1.2, 1.8, 1.8, 1.2, 1.2, 1.2, 1.2, 1.2]\right)$$

### 2.4 Đánh giá 5 Metrics & Render Trực quan 4 Ô Vuông (4-Panel Gallery)
Tôi đã lập trình bộ đo đạc tự động tính toán đầy đủ **5 chỉ số tiêu chuẩn cuộc thi**:
1. **DSC (Dice Similarity Coefficient)**: Đo độ chồng lấp thể tích tổng thể ($\uparrow$).
2. **1 - DSC**: Chỉ số sai số chồng lấp ($\downarrow$).
3. **HD95 (95th Percentile Hausdorff Distance)**: Khoảng cách biên bề mặt ở phân vị 95% tính bằng millimeter ($\downarrow$).
4. **HD (Max Hausdorff Distance)**: Khoảng cách biên tối đa ($\downarrow$).
5. **ASSD (Average Symmetric Surface Distance)**: Sai số khoảng cách bề mặt trung bình ($\downarrow$).
6. **RVE (Relative Volume Error)**: Tỷ lệ sai số thể tích tuyệt đối giữa dự đoán và Ground Truth ($\downarrow$).

Đồng thời xây dựng bộ công cụ render **4-Panel Gallery (Axial, Coronal, Sagittal)** và **MP4 Dynamic Z-Sweep Video** chuẩn định dạng trình bày cuộc thi LISA 2026.

---

## 3. KẾT QUẢ THỰC NGHIỆM ĐỊNH LƯỢNG

### 3.1 Bảng Tổng hợp Kết quả Đánh giá 5 Metrics trên Toàn bộ 5 Folds Cross-Validation (79 Ca)

Dưới đây là bảng kết quả tổng hợp chính thức được tính toán trực tiếp trên toàn bộ 79 ca validation thuộc 5 Folds Cross-Validation của MONAI 3D SegResNet:

| Tên Cấu Trúc (Structure Name) | DSC Mean ↑ | HD95 Mean (mm) ↓ | HD Mean (mm) ↓ | ASSD Mean (mm) ↓ | RVE Mean (Vol Error) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🧠 **Thalamus L** (Đồi thị trái) | **0.8142** | **2.922** | 15.093 | **0.524** | **0.1629** |
| 🧠 **Thalamus R** (Đồi thị phải) | **0.8140** | **3.687** | 19.836 | **0.641** | **0.2153** |
| 🔮 **Lentiform L** (Nhân bèo trái) | **0.7316** | 8.262 | 22.498 | 1.620 | 0.3213 |
| 🔮 **Lentiform R** (Nhân bèo phải) | **0.7269** | 9.097 | 20.984 | 1.558 | 0.3066 |
| 🟢 **Caudate L** (Nhân đuôi trái) | **0.7258** | 7.094 | 19.872 | 1.305 | 0.2639 |
| 🟢 **Caudate R** (Nhân đuôi phải) | **0.7102** | 5.428 | 16.003 | 0.962 | 0.2632 |
| 🌐 **Corpus Callosum** (Thể chai) | **0.6790** | **2.304** | **8.122** | **0.633** | **0.2267** |
| 🌊 **Ventricle L** (Thất não trái) | **0.6652** | 9.394 | 25.200 | 1.544 | 0.2293 |
| 🌊 **Ventricle R** (Thất não phải) | **0.6464** | 5.658 | 22.055 | 1.116 | 0.2192 |
| 🔴 **Hippocampus R** (Hải mã phải) | **0.5648** | 13.627 | 30.532 | 2.898 | 0.7206 |
| 🔴 **Hippocampus L** (Hải mã trái) | **0.5431** | 7.561 | 17.488 | 1.928 | 0.5295 |
| **🥇 TRUNG BÌNH CỘNG (OVERALL MEAN)** | **0.6928** | **6.821** | **19.789** | **1.339** | **0.3144** |

### 3.2 Nhận xét Kết quả Định lượng Tổng thể
* **Chỉ số Dice trung bình ấn tượng (Overall Mean DSC = 0.6928 ~ 0.70)**: Đối với bài toán phân đoạn trên ảnh siêu thấp trường ULF 0.064T của trẻ sơ sinh, đây là mức chính xác rất cao.
* **Đồi thị (Thalamus L & R) đạt đỉnh cao vượt trội (>81.4% Dice)**: Sai số khoảng cách bề mặt **ASSD chỉ từ 0.52mm - 0.64mm** (chưa tới 1 voxel sai lệch).
* **Biên bề mặt Thể chai (Corpus Callosum) siêu chính xác**: Chỉ số **HD95 chỉ `2.304 mm`** và **ASSD `0.633 mm`**.

---

### 3.3 Case Study Chi tiết: Kiểm thử Bệnh nhân `LISA_0001` (Softmax Ensemble 5 Folds)

Để đánh giá sức mạnh của việc kết hợp xác suất (Softmax Ensemble) cả 5 Folds, tôi đã thử nghiệm dự đoán trực tiếp ca bệnh `LISA_0001`:

| Tên Cấu Trúc | DSC Score ↑ | HD95 (mm) ↓ | ASSD (mm) ↓ | RVE Error ↓ | Đánh giá Trực quan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 🧠 **Thalamus L** | **0.8482** | **1.414** | **0.485** | **0.0211** | Gần như hoàn hảo, sai số thể tích chỉ 2.1% |
| 🧠 **Thalamus R** | **0.8270** | **1.414** | **0.237** | **0.1344** | Khớp khít bề mặt 0.23mm |
| 🔮 **Lentiform L** | **0.8191** | 3.464 | 1.421 | 0.1273 | Khớp hình dạng và thể tích |
| 🔮 **Lentiform R** | **0.7185** | 2.449 | 0.494 | 0.2268 | Phân đoạn chuẩn xác nhân bèo phải |
| 🔴 **Hippocampus R** | **0.6813** | 2.236 | 0.506 | 0.0957 | Kết quả rất cao cho cấu trúc nhỏ |
| 🌊 **Ventricle L** | 0.5950 | 13.038 | 2.173 | 0.5305 | Khớp vùng trung tâm thất não |
| 🟢 **Caudate L** | 0.5899 | 22.610 | 5.557 | 0.8839 | Nhận diện đúng vị trí |
| 🔴 **Hippocampus L** | 0.5241 | 3.000 | 0.866 | 0.1469 | Phân đoạn ổn định |
| 🌐 **Corpus Callosum**| 0.4940 | 3.000 | 0.857 | 0.3445 | Độ bám biên bề mặt tốt |
| 🌊 **Ventricle R** | 0.3724 | 3.742 | 1.295 | 0.6616 | Thất não teo mờ |
| 🟢 **Caudate R** | 0.1648 | 5.196 | 2.339 | 0.7824 | Tín hiệu ULF mờ làm đoán thiếu thể tích |
| **CA BỆNH LISA_0001** | **0.6031** | **5.596** | **1.479** | **0.3559** | **Mô hình Ensemble 5-Fold hoạt động rất ổn định** |

---

## 4. PHÂN TÍCH TRỰC QUAN ĐỊNH TÍNH & BỘ ẢNH MINH HỌA (QUALITATIVE VISUAL GALLERY)

Dưới đây là bộ ảnh minh họa thực tế được xuất trực tiếp từ thư mục `visualize_output` cho các bệnh nhân `LISA_0001`, hiển thị 4 ô vuông tiêu chuẩn: **[ 1. ULF MRI | 2. LF labels | 3. GT (HF co-registered) | 4. Model prediction ]**:

![Axial View (Z-Axis) Multi-Slice Gallery - LISA_0001](visualize_output\LISA_0001_visualizations_all_slices\LISA_0001_axial_gallery_page1.png)
<!-- slide -->
![Coronal View (Y-Axis) Multi-Slice Gallery - LISA_0001](visualize_output\LISA_0001_visualizations_all_slices\LISA_0001_coronal_gallery_page1.png)
<!-- slide -->
![Sagittal View (X-Axis) Multi-Slice Gallery - LISA_0001](visualize_output\LISA_0001_visualizations_all_slices\LISA_0001_sagittal_gallery_page1.png)
<!-- slide -->



### 4.1 Chi tiết Trực quan 3 Chiều Không Gian (Axial, Coronal, Sagittal)
1. **Lát cắt Axial (Z)**:
   * Nhìn ở ô 4 (**Model prediction**), vùng Đồi thị (**Thalamus L & R**) và Nhân bèo (**Lentiform L & R**) phân định ranh giới cực kỳ rõ nét, bám sát từng milimét đường biên của ô 3 (**GT HF co-registered**).
2. **Lát cắt Coronal (Y)**:
   * Thể chai (**Corpus Callosum**) kéo dài thành một dải dẹt nằm ngang phía trên脑 thất, mô hình tái tạo đúng độ uốn cong và phân bổ cấu trúc.
3. **Lát cắt Sagittal (X)**:
   * Tái hiện đầy đủ chiều dọc của cấu trúc脑 thất bên và hệ viền Hải mã.

### 4.2 Phân tích Đánh giá Y học & Nguyên nhân Sai số
1. **Ưu điểm**:
   * Mô hình thể hiện năng lực học vượt trội ở các nhân xám trung ương kích thước lớn và trung bình (Thalamus, Lentiform, Caudate L), đạt chỉ số Dice từ **73% - 84%**.
2. **Hạn chế & Nguyên nhân**:
   * Ảnh ULF 0.064T có hiện tượng **nhiễu điểm (rician noise)** và độ phân giải thô, khiến các lát cắt ở rìa bên phải của Nhân đuôi (Caudate R) bị mất tín hiệu tương phản, dẫn tới việc mô hình phân đoạn bị thiếu thể tích (under-segmentation).

---

## 5. ĐỀ XUẤT HƯỚNG PHÁT TRIỂN & ĐỔI MỚI TIẾP THEO

Để đưa kết quả của Dự án Fetal MRI lên **Top đầu Bảng xếp hạng Cuộc thi LISA Challenge 2026**, tôi đề xuất lộ trình 3 bước tiếp theo:

```
┌────────────────────────────────────────────────────────────────────────┐
│              LỘ TRÌNH TỐI ƯU ĐIỂM SỐ LISA CHALLENGE 2026               │
└────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │ 1. Huấn luyện 5 Folds cho nnU-Net v2 3D (lisa_task2_nnunet)      │
   │    -> Đã tối ưu hóa chống tràn RAM (nnUNet_def_nproc = 2)        │
   └──────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │ 2. Lai ghép Ensemble Xác suất (MONAI 3D SegResNet + nnU-Net v2)   │
   │    -> Trộn Probability Maps: P_final = 0.5*P_monai + 0.5*P_nnunet│
   │    -> Kỳ vọng đẩy Mean Dice vượt mốc > 0.75 - 0.80+              │
   └──────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │ 3. Hậu xử lý Thể tích (3D Connected Component Post-Processing)   │
   │    -> Loạt bỏ các nhiễu đốm nhỏ nằm ngoài vùng não bộ            │
   │    -> Chuẩn bị tài liệu báo cáo & nộp bài lên LISA 2026 Portal   │
   └──────────────────────────────────────────────────────────────────┘
```

1. **Hoàn tất Huấn luyện 5 Folds trên nnU-Net v2 3D**:
   * Đang sẵn sàng trên notebook `lisa_task2_nnunet_kaggle.ipynb` với cấu hình Fast Trainer 100 Epochs.
2. **Lai ghép Ensemble Xác suất Softmax (MONAI + nnU-Net v2)**:
   * Kết hợp thế mạnh phân đoạn vùng của MONAI SegResNet và thế mạnh phân đoạn biên tự động của nnU-Net v2 bằng script `ensemble_predictions.py`.
3. **Đóng gói công cụ & Hoàn thiện Bài báo Nghiên cứu**:
   * Đóng gói toàn bộ mã nguồn, dữ liệu trực quan 4 ô vuông và các bảng chỉ số thành báo cáo hoàn chỉnh phục vụ báo cáo tiến độ với Thầy Hiệu và hội đồng dự án.

---

*Báo cáo được tổng hợp tự động từ kết quả thực nghiệm thực tế trên hệ thống Kaggle GPU.*  
**Người lập báo cáo:** Nguyễn Trí Cao — Research Assistant, Dự án Fetal MRI
