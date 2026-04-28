---
agent: agent
---
## Task
Trích xuất **hoa văn/hoạ tiết văn hóa** từ ảnh trong Viet-Cultural-VQA (chỉ có ảnh + mô tả JSON, không có nhãn), tạo ảnh texture mới và metadata đi kèm.

## Requirements
- Luôn chạy **Pattern Presence Filtering** trước khi xử lý ảnh.
- Chỉ trích xuất khi metadata cho thấy khả năng có hoa văn (gốm, vải, chạm khắc, kiến trúc, hoa văn...).
- Nếu không có hoa văn → trả về `No extractable pattern` và bỏ qua.
- Dùng text metadata như **weak guidance**, không coi là ground truth.
- Xuất: ảnh texture tileable, mask, metadata JSONL (image_id, pattern_type, metrics).

## Constraints
- Dataset không có nhãn segmentation.
- Tránh trích xuất nhầm ở cảnh ẩm thực hoặc vật thể không có hoa văn.
- Chạy trong môi trường conda `vnc`.

## Success Criteria
- Pipeline chạy được trên JSON splits của dataset.
- Tỷ lệ false extraction thấp đối với ảnh không có hoa văn.
- Output texture có chất lượng lặp lại ổn định (tileable) và mask rõ.