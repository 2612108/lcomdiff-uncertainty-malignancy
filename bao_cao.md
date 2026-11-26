---
title: "Đánh giá bài L-CoM-Diff (bản nộp JIIM, mã JDIM-S-26-05513) và khuyến nghị trước khi chuyển sang Machine Vision and Applications"
---

*Người soạn: Claude (trợ lý AI) cho Quang-Tuyen Lai. Ngày 23/11/2026. Tài liệu nội bộ để anh và thầy Nghĩa xem.*

# 1. Kết luận ngắn

**Em khuyên không chuyển bài này sang Machine Vision and Applications (MVA) ở dạng hiện tại, và cũng không sửa nhẹ rồi nộp.** Các mô hình CÓ được huấn luyện thật (trọng số và chỉ số lưu trong ~/lung-nodule-ai-8001/backend/weights; Dice tốt nhất của L-CoM-Diff 0,651 khớp với 65,24 % trong bài), nhưng một phần hình và bảng (FROC, ma trận nhầm lẫn của các mô hình đối chứng) được gõ tay trong script chứ không sinh từ kết quả đánh giá, và "tập kiểm tra" 552 nốt chính là tập validation dùng để chọn mô hình. Nộp như vậy có nguy cơ bị coi là sai phạm khoa học, ảnh hưởng tới thầy (tác giả liên hệ).

Hướng an toàn: (1) anh xác nhận với thầy nguồn gốc số liệu; (2) nếu không có kết quả thực nghiệm gốc thì dừng hẳn bài này; (3) dồn sức vào bài mới về mô hình khuếch tán 3D đang chạy (đã thiết kế lại từ đầu, có kiểm định ngoài trên NLST, số liệu sinh từ mã và lưu đầy đủ).

# 2. Tóm tắt nội dung bài

- **Đề tài:** L-CoM-Diff, khung đa nhiệm gồm (i) mô hình khuếch tán 2.5D có tự điều kiện (self-conditioning), lấy mẫu DDIM 12 bước, chạy 5 lần để lấy bản đồ bất định ranh giới (độ lệch chuẩn "hiệu chỉnh Bessel"); (ii) bộ phân loại AU-CoM (VGG-3D + ResNet-3D, cổng chú ý theo bản đồ bất định) chia nốt thành 3 nhóm theo điểm ác tính trung bình của bác sĩ LIDC (<2,5 / 2,5–3,5 / ≥3,5); (iii) bản đồ giải thích 3D Gradient SHAP.
- **Dữ liệu:** chỉ LIDC-IDRI, 2.651 nốt, chia theo bệnh nhân: 2.099 nốt huấn luyện / 552 nốt kiểm tra (191 lành, 256 rating 3, 105 ác).
- **Kết quả công bố:** độ chính xác 3 lớp 89,67 %, F1 ác tính 82,23 %, Dice 3D 65,24 %, "chỉ 11 dương tính giả", hơn 3D ResUNet +21,55 điểm; so với 9 mô hình; có cả TensorRT INT8 và tích hợp PACS.
- **Tình trạng:** file PDF là bản đã nộp *Journal of Imaging Informatics in Medicine* (JIIM, mã JDIM-S-26-05513) – JIIM đã từ chối (anh xác nhận, có ảnh chụp); sau đó nộp *Signal, Image and Video Processing* (SIVP) – từ chối 23/11/2026 và được thầy chuyển (transfer) sang *Machine Vision and Applications*. Không có nộp trùng.

# 3. Kết quả em tự kiểm chứng

## 3.1 Nguồn gốc hình và số liệu (nghiêm trọng nhất)

**Phần có thật:** mã huấn luyện và trọng số nằm trong ứng dụng cổng 8001 (`~/lung-nodule-ai-8001/backend`: trainer.py, model_arch.py, med_seg_diff_wrapper.py; weights/lcomdiff_*_best.pth và trọng số của 9 mô hình đối chứng; *_best_metrics.json). Dice validation tốt nhất đã lưu: L-CoM-Diff 0,651; SANet 0,754; Swin UNETR 0,738; NoduleNet 0,743; MedSegDiff 0,481; TransUNet 0,696; CoM-Dec 0,723. Tập "val" trong dataset.py (chia 80/20 theo bệnh nhân) chính là 552 nốt được gọi là "tập kiểm tra độc lập" trong bài → mô hình được chọn trên chính tập kiểm tra. Lưu ý: loss phân loại tốt nhất của L-CoM-Diff là 0,058, thấp bất thường so với các mô hình khác (~0,7) – cần kiểm tra rò rỉ nhãn.

**Phần không sinh từ thực nghiệm:** các file dựng bài trong thư mục của công cụ AI trước đây (`~/.gemini/antigravity-cli/brain/3c1a632c-.../scratch/`) và các script `update_*_plots.py` trong ứng dụng 8001:

| Thành phần trong bài | Cách được tạo (theo mã nguồn) |
|---|---|
| Đường cong FROC (Fig. 11) | `generate_fig8.py`: các giá trị độ nhạy được **gõ tay** cho 8 mô hình (vd. L-CoM-Diff 84,5 / 89,2 / 93,6 …). Bài toán của bài không có bộ phát hiện nốt nên không thể có FROC thật. |
| 10 ma trận nhầm lẫn (Fig. 12) | `generate_3x3_confusion_matrices.py`: ma trận **nhập tay** dạng `np.array([[176,12,3],…])`, tiêu đề gõ sẵn; 8/9 mô hình đối chứng có ma trận **không khớp** với Bảng 2. |
| Hình so sánh định tính (Fig. 13, bản nộp) | Dùng lát CT thật, nhưng: mặt nạ của Swin UNETR và L-CoM-Diff gần như là các đĩa tròn giống hệt nhau (chú thích lại nói Swin "xóa gai tua" – không thấy gai nào); bản đồ bất định là các vòng tròn lý tưởng; cột "3D Grad-SHAP" trông như chính ảnh CT tô màu (cả xương sườn, mạch máu đều "nóng"). Trong thư mục còn script `generate_rich_paper_figures.py` tạo ảnh CT **mô phỏng** với "dự đoán" L-CoM-Diff = **sao chép nhãn** (`our_pred = gt_mask.copy()`) – có thể dùng ở bản nháp trước. |
| Phần cứng | Bảng 1 ghi GPU RTX 5060 Ti 16 GB; máy này chỉ có T400 và (từ 21/11) RTX 3060 – cần ghi đúng phần cứng đã dùng. |
| Ma trận của mô hình đối chứng trong ứng dụng 8001 | `update_swinunetr_plots.py`, `update_transunet_plots.py`… mỗi file có một ma trận `np.array([...])` gõ tay; chỉ `calculate_standard_3x3_matrix.py` (ResUNet) thực sự chạy mô hình trên dữ liệu. |

Vì trọng số còn đủ, **có thể cứu bài bằng cách đánh giá lại toàn bộ từ trọng số đã lưu** bằng một script duy nhất: chạy 10 mô hình trên cùng tập nốt, lưu dự đoán từng nốt, rồi sinh mọi bảng/hình từ file đó. Muốn khách quan thì còn phải có tập kiểm tra chưa từng dùng để chọn mô hình (vd. nốt NLST độc lập – đã có sẵn từ bài 1/bài 2).

## 3.2 Tài liệu tham khảo (kiểm tra từng DOI qua Crossref/arXiv)

| TLTK | Vấn đề |
|---|---|
| [6] NoduleNet (MICCAI 2019) | DOI 10.1007/978-3-030-32245-8_30 trỏ tới bài **khác** (phân đoạn u dây thần kinh tiền đình). |
| [13] ShapeField-lung | DOI ghi 10.1038/s41746-025-01420-x **không tồn tại**; DOI đúng là 10.1038/s41746-025-02041-y. |
| [19] MedSegDiff-V2 | Sai tên tác giả (thật: Wu, Ji, Fu …). |
| [22] "MedSegLatDiff" arXiv 2512.01292 | Tên bài thật là "Diffusion Model in Latent Space for Medical Image Segmentation Task" – tên ghi trong bài không khớp. |
| [23] LCTfound (IEEE TPAMI 2026) | DOI 10.1109/tpami.2025.3512984 **không tồn tại**; không tìm thấy bài này. |
| [24] TANGERINE | Sai toàn bộ tác giả (thật: McConnell, Vasudev, Yamada …). |
| [2] "3D ResUNet" | Trích bài về cuộc thi SNEMI3D (ảnh kính hiển vi điện tử não) – không phải mô hình nốt phổi. |

## 3.3 Mâu thuẫn số liệu và phương pháp (tóm tắt, chi tiết ở bản phản biện tiếng Anh)

- 814 + 204 = 1.018 "bệnh nhân" nhưng LIDC chỉ có 1.010 bệnh nhân (1.018 là số phim) → có thể đã chia theo phim, không theo bệnh nhân.
- "2.651 nốt được ≥2/4 bác sĩ đánh dấu" – thực tế 2.651 là số nốt được **ít nhất 1** bác sĩ đánh dấu (em đếm lại bằng pylidc hôm nay ra đúng 2.651).
- Độ chính xác "validation" trong Fig. 9 bằng đúng độ chính xác trên tập kiểm tra (89,67 %) → chọn mô hình trên tập kiểm tra.
- "11 dương tính giả", "độ nhạy phát hiện 99,46 %", FROC: dùng chỉ số phát hiện cho bài toán phân loại nốt đã được cắt sẵn tại tâm.
- Nhãn là điểm nghi ngờ của bác sĩ, không phải Lung-RADS hay giải phẫu bệnh, nhưng bài gọi là "Lung-RADS 4B/4X", "dấu hiệu mô bệnh học", "giảm sinh thiết".
- TensorRT INT8, tích hợp PACS/DICOM SR: không có phương pháp, và phần Hạn chế lại ghi TensorRT là "hướng phát triển".

# 4. Phản biện độc lập (tác tử không biết cách bài được làm)

**Quyết định: TỪ CHỐI (Reject).** Muốn nộp lại phải phân tích lại toàn bộ chứ không phải sửa. 11 vấn đề chính: (M1) Fig. 12 mâu thuẫn Bảng 2; (M2) dùng chỉ số phát hiện cho bài toán phân loại; (M3) không có tập validation, chọn trên tập test, chỉ 1 seed; (M4) số lượng bệnh nhân/nốt không khớp LIDC; (M5) nhãn bị gọi sai tên (Lung-RADS, mô bệnh học); (M6) mô hình đối chứng không mô tả cách huấn luyện, thiếu baseline kích thước nốt; (M7) ablation lẫn lộn kiến trúc; (M8) thống kê sơ sài, không khoảng tin cậy, không AUC; (M9) bản đồ bất định và SHAP không được kiểm chứng, cùng một "ID 218" hiện hai nốt khác nhau; (M10) số FLOPs/thời gian không khớp số lượt chạy mạng, TensorRT/PACS không có cơ sở; (M11) tính mới hạn chế. Bản đầy đủ: file *Phan_bien_doc_lap_LCoMDiff_EN.docx*.

# 5. Khuyến nghị cụ thể

1. **Không bấm "Transfer" sang MVA** với bản này.
2. Đánh giá lại toàn bộ từ trọng số gốc (đang chạy) theo kế hoạch cứu bài.
3. Nếu muốn cứu bài: (a) đánh giá lại 10 mô hình từ trọng số đã lưu trên 552 nốt LIDC và trên nốt NLST độc lập (kiểm định ngoài), lưu dự đoán từng nốt; (b) bỏ FROC/"độ nhạy phát hiện"/"dương tính giả mỗi phim"; (c) sinh mọi bảng/hình tự động từ file dự đoán; (d) kiểm tra rò rỉ nhãn (loss phân loại 0,058); (e) sửa toàn bộ TLTK; (f) phản biện thử lại. Em ước tính 1–2 tuần, và kết quả có thể kém hơn số hiện tại – phải chấp nhận báo số thật.
4. Nếu số thật không còn nổi bật: dừng bài này. Ý tưởng "khuếch tán + bất định + phân loại ác tính" đang được làm lại đúng cách trong bài mới (mô hình khuếch tán 3D trong không gian tiềm ẩn làm bộ phân loại, kiểm định ngoài trên các nốt NLST độc lập, so với CNN/FMCIB của bài 1, đề cương khóa trước khi chạy).
5. Bài học ghi nhận: mọi con số và hình trong bài phải sinh tự động từ file kết quả thực nghiệm; mọi DOI phải kiểm tra qua Crossref; luôn phản biện thử độc lập trước khi nộp.
