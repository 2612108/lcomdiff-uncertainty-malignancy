---
title: "Kế hoạch cứu bài L-CoM-Diff cho Machine Vision and Applications (Springer)"
---

*Soạn 23/11/2026. Bài đã được thầy chuyển (transfer) từ SIVP sang MVA; tạp chí có thể yêu cầu nộp bản thảo mới trong vài ngày tới.*

# 1. Kết quả đối chiếu mã nguồn thật (~/lung-nodule-ai-8001/backend) với bài

| Bài viết ghi | Mã thực tế làm | Xử lý |
|---|---|---|
| Bộ phân loại AU-CoM có đầu softmax 3 lớp, loss CE trọng số [1,0.8,1.8] | AUCoMClassifier3D **không có đầu 3 lớp**; chỉ có đầu hồi quy điểm ác tính 1–5 (+5 thuộc tính). 3 nhóm = cắt điểm dự đoán tại 2,5 và 3,5 | Viết lại Phương pháp đúng với mã |
| Bản đồ bất định = độ lệch chuẩn (Bessel) của 5 lần lấy mẫu, DDIM 12 bước | Mã validation: 10 lần lấy mẫu, DDIM 50 bước, "bất định" = \|p̄ − 0,5\| × 0,1 (thực chất là độ *chắc chắn*) | Mô tả đúng; xem lại cách tính bất định trong suy luận; kiểm tra lại bằng thí nghiệm |
| Tập kiểm tra độc lập 552 nốt | 552 nốt = tập *validation* dùng chọn checkpoint | Gọi đúng là tập phát triển; thêm kiểm định ngoài trên NLST |
| Loss phân loại 0,058 "bất thường" | Do L-CoM-Diff validation dùng focal-BCE nhị phân, các mô hình khác dùng CE 3 lớp → **không phải rò rỉ nhãn**, chỉ khác hàm loss | Ghi rõ |
| FROC, độ nhạy phát hiện, "11 FP" | Ma trận/FROC gõ tay | Bỏ hoàn toàn; tính lại mọi chỉ số từ dự đoán thật |
| GPU RTX 5060 Ti | Máy này: T400 (đến 20/11), RTX 3060 (từ 21/11) | Ghi đúng phần cứng đã huấn luyện |

Điểm thuận lợi: tiền xử lý của ứng dụng 8001 (1 mm, 64³, cửa sổ [-1000, 400]) trùng với bộ khối NLST đã chuẩn bị cho bài 1, nên kiểm định ngoài làm được ngay mà không phải huấn luyện lại.

# 2. Các bước

**A. Đánh giá lại từ trọng số đã lưu (2–3 ngày máy).** Một script duy nhất chạy 10 mô hình (L-CoM-Diff và 9 đối chứng có trọng số) trên (i) 552 nốt LIDC (tập phát triển) và (ii) nốt NLST độc lập không thuộc LUNA25, chưa từng dùng để chọn mô hình (kiểm định ngoài, nhãn ác tính theo giải phẫu bệnh/chẩn đoán). Lưu dự đoán từng nốt: điểm ác tính, nhóm 3 lớp, mặt nạ, Dice.

**B. Thống kê đúng chuẩn.** AUC (ác tính vs không) có khoảng tin cậy bootstrap theo bệnh nhân, DeLong so với từng mô hình; độ chính xác 3 lớp, F1, ma trận nhầm lẫn sinh tự động; Dice theo nốt; baseline chỉ dùng kích thước nốt; hiệu chỉnh đa so sánh. Bỏ FROC/FP/"phát hiện".

**C. Viết lại bản thảo cho MVA.** Phương pháp mô tả đúng mã; số liệu chỉ lấy từ file kết quả (script tự điền); sửa 7 tài liệu tham khảo sai, kiểm tra mọi DOI; bỏ các tuyên bố TensorRT/PACS/mô bệnh học/Lung-RADS; khai báo dùng AI, dữ liệu, mã; khai báo trùng dữ liệu với bài rating-3 (GSETS, cùng LIDC và cùng cách chia) nếu biên tập yêu cầu; định dạng theo hướng dẫn tác giả MVA (cần anh gửi file PDF hướng dẫn hoặc em đọc khi trang mở được).

**D. Phản biện thử độc lập** rồi sửa; bàn giao gói nộp lên Drive.

# 3. Rủi ro phải chấp nhận
- Số thật có thể thấp hơn nhiều so với bản cũ (89,67 %). Bài sẽ được viết lại theo số thật, không giữ số cũ.
- Nếu L-CoM-Diff không hơn các đối chứng trên NLST, thông điệp bài chuyển thành "đánh giá trung thực, kèm kiểm định ngoài" – vẫn có thể đăng nhưng yếu hơn; thầy quyết định có nộp tiếp hay rút.
- Nếu MVA yêu cầu nộp trước khi xong: xin gia hạn (thường được 2–4 tuần).
