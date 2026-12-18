# Hướng dẫn nộp bài L-CoM-Diff – Machine Vision and Applications (Springer)

**Tên bài:** Does diffusion sampling uncertainty help lung nodule malignancy classification? The L-CoM-Diff pipeline with external validation on screening CT

**Tác giả:** Quang-Tuyen Lai (tác giả 1), Thanh-Nghia Nguyen (tác giả liên hệ, nghiant@hcmute.edu.vn).

**Tình trạng (cập nhật 11/12/2026):** bản cũ chuyển từ SIVP sang MVA (Submission ID a96fbd3a-bea3-4186-8723-80973016c083) đã bị MVA từ chối ngày 11/12/2026. Bản mới (v2, viết lại toàn bộ) được nộp như **bài mới (New submission)**. Cover letter đã khai báo trung thực lần từ chối này và nêu rõ bản mới khác thế nào. **18/12/2026: theo ý thầy, thư gửi tạp chí viết như bài mới hoàn toàn, không nhắc các phiên bản cũ.**

**Hình thức xuất bản:** Subscription (không mất phí). **Không** chọn Open Choice.

## File tải lên (lấy từ thư mục Drive "Goi_nop_MVA_20261211")
| Loại file trên hệ thống | File |
|---|---|
| Manuscript | Manuscript_LCoMDiff_MVA.docx (Word, đã có trang tiêu đề, tóm tắt 246 từ, 6 từ khóa, Statements and Declarations). Nếu hệ thống đòi thêm PDF thì dùng Manuscript_LCoMDiff_MVA.pdf |
| Figure | figures/Fig1.eps … Fig5.eps (hình vector). Nếu hệ thống báo lỗi EPS thì dùng Fig1.tif … Fig5.tif (600 dpi) |
| Cover letter | Cover_letter_MVA.docx (hoặc Cover_letter_MVA.pdf) |
| Title page | Không cần file riêng: trang tiêu đề đã nằm ở trang 1 của bản thảo (MVA phản biện một chiều, single-blind) |

Hướng dẫn tác giả của MVA khuyến khích LaTeX nhưng **chấp nhận Word (.docx)**, nên mình nộp Word.

## Các bước điền
1. Đăng nhập tài khoản Springer của thầy, vào trang nộp bài của Machine Vision and Applications, chọn **Submit a new manuscript** (không dùng lại bài đã bị từ chối).
2. Tải lên các file mới ở bảng trên, đúng loại file (Manuscript, Figure, Cover letter). Tên bài: dùng đúng tên mới trong bản thảo ("Does diffusion sampling uncertainty help lung nodule malignancy classification? ...").
3. Article type: **Original Paper** (Original Article).
4. Title, Abstract, Keywords: copy từ trang 1 của Manuscript_LCoMDiff_MVA.docx. Từ khóa: Diffusion models; Uncertainty estimation; Pulmonary nodule; Image segmentation; Computed tomography; External validation.
5. Authors: Quang-Tuyen Lai (tác giả 1, ORCID 0009-0003-9898-9696, 2612108@student.hcmute.edu.vn); Thanh-Nghia Nguyen (**chọn "Corresponding author"**, ORCID 0000-0001-7366-2257). Đơn vị: Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCM-UTE), 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam.
6. Declarations (hệ thống hỏi lại, điền giống mục Statements and Declarations cuối bài):
   - Funding: "The authors did not receive support from any organization for the submitted work."
   - Competing interests: "The authors have no relevant financial or non-financial interests to disclose."
   - Ethics approval / Consent: dữ liệu công khai, đã ẩn danh (LIDC-IDRI, NLST qua TCIA/IDC) → Not applicable.
   - Data availability: dán đúng câu trong bài (LIDC-IDRI DOI 10.7937/K9/TCIA.2015.LO9QL9SX; NLST qua TCIA/IDC).
   - Code availability: "available from the corresponding author on reasonable request".
7. Sử dụng AI: nếu hệ thống hỏi, trả lời "Yes"; nội dung khai báo đã nằm trong phần Methods của bài (MVA yêu cầu khai trong Methods).
8. Nếu hệ thống hỏi bài đã từng nộp tạp chí này chưa: chọn **Có** và ghi mã a96fbd3a-bea3-4186-8723-80973016c083 (bản cũ, bị từ chối 11/12/2026); giải thích ngắn: bản mới là nghiên cứu làm lại (sửa lỗi khối phân loại, thêm kiểm định ngoài NLST, ablation 3 seed). (Cover letter không nhắc chuyện này theo ý thầy; chỉ trả lời đúng nếu hệ thống hỏi.)
9. Suggested reviewers (nếu bắt buộc): báo em, em đề xuất tên kèm email cơ quan đã kiểm chứng.
10. Xem bản PDF hệ thống tạo ra: kiểm tra đủ 5 hình, các bảng, phương trình; rồi bấm Approve / Submit.

## Sau khi nộp
- Báo em mã bài mới của MVA (Manuscript number) để em ghi vào bộ nhớ và bảng tạp chí chung của hai máy.
- Không nộp bài này ở tạp chí khác trong thời gian chờ.

## Lưu ý trung thực
Phản biện thử độc lập (26/11/2026) cho bản v2 vẫn đánh giá **Major revision**. Các điểm chính: so sánh với đối chứng chưa nhiều seed, chưa có kiểm định tương đương, đường kính tham chiếu khác nguồn giữa nốt lành và nốt ác ở NLST, các đối chứng là bản tự cài lại. Bài có thể bị yêu cầu sửa lớn; khi có nhận xét thật em sẽ làm theo đúng yêu cầu.
