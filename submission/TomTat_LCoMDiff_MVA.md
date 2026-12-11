# Tóm tắt bài L-CoM-Diff (bản nộp Machine Vision and Applications, 11/12/2026)

**Câu hỏi:** mô hình diffusion phân đoạn nốt phổi cho ra một mặt nạ khác nhau mỗi lần lấy mẫu. Độ phân tán giữa các lần lấy mẫu là một "bản đồ độ bất định" miễn phí. Bản đồ này có giúp bộ phân loại mức nghi ngờ ác tính (AU-CoM) tốt hơn không?

**Dữ liệu:** huấn luyện trên LIDC-IDRI; kiểm định ngoài trên 2.381 nốt của 646 người tham gia NLST có kết quả ung thư (không dùng để huấn luyện hay chọn mô hình).

**So sánh:** 9 quy trình đối chứng được huấn luyện lại (3D ResUNet, Swin UNETR, TransUNet, MedSegDiff, …) và đường kính nốt đo cùng một cách cho mọi nốt.

**Kết quả chính:**
- AUC ngoài của L-CoM-Diff 0,923, cạnh tranh với các quy trình khác.
- Bản đồ độ bất định **không giúp đo được**: bỏ bản đồ đi, AUC chỉ đổi −0,004.
- Đường kính nốt (đo từ mặt nạ) đạt 0,929, ngang các mạng nơ-ron.
- Bộ phân đoạn diffusion kém chính xác hơn và chậm hơn nhiều so với mạng tích chập và transformer.

**So với bản đã chuyển từ SIVP:** em đã kiểm tra lại toàn bộ và sửa các lỗi nghiêm trọng (tập LIDC dùng để chọn mô hình bị gọi nhầm là tập kiểm tra độc lập, một số bảng không sinh từ dự đoán thật, 4 lỗi trong khối phân loại), bỏ các phần đo phát hiện, Lung-RADS, mô bệnh học. Kết luận vì thế đổi thành kết quả âm tính, trung thực.

**Chỉnh theo thầy (bản bài 6):** đơn vị viết "HCM-UTE"; phần Acknowledgements mở đầu bằng câu cảm ơn trường HCM-UTE.

**Rủi ro:** phản biện thử độc lập vẫn đánh giá Major revision (đối chứng một lần chạy, chưa có kiểm định tương đương, đường kính tham chiếu ở NLST khác nguồn giữa nốt lành và nốt ác).
