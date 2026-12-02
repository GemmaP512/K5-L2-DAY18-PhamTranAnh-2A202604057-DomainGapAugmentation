# Báo cáo Day 18

Mã số: 2A202604057
Link fork GitHub: https://github.com/GemmaP512/K5-L2-DAY18-PhamTranAnh-2A202604057-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, NVIDIA Tesla T4 (device 0). Các lượt dùng seed 0, quy trình train phiên bản 2, iterations 400, imgsz 480 và freeze 10.

## 1. Dữ liệu và rà nhãn

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh mô phỏng để lựa chọn và 24 ảnh mô phỏng để đo domain gap. Hai XML được rà lại trên công cụ HTML và chốt trước khi chạy các kết quả trong báo cáo. Tập test_real chỉ dùng để đánh giá và chọn cấu hình; cấu hình đổi phong cách của thu4 dùng ảnh real_train làm tham chiếu màu.

| Tập ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | car sau lọc | person sau lọc |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 135 | 1 | 1 | 7 | 111 | 26 |
| real_train (30 ảnh) | 176 | 0 | 1 | 1 | 166 | 11 |

Số liệu đối chiếu được tính bằng công cụ lab từ XML cuối cùng. Ví dụ, ở `r027.jpg`, box car sát mép trái được chỉnh từ (3, 163, 51, 183) thành (3, 163, 52, 188); ở `r029.jpg`, một box car được thêm tại (187, 149, 200, 161). Trong tập train, `r060.jpg` có thêm box car 12×12 pixel. Đây là trường hợp sát ngưỡng kích thước: cần xem ở độ phân giải gốc và bám phần vật thể nhìn thấy, tránh quyết định theo kích thước sau phóng to.

Một lỗi gán nhãn là box car ở vùng nắp capo của xe mang camera: box sát đáy `r019.jpg` và box tại (126, 268, 390, 300) trong `r069.jpg` đã bị xóa. Các ảnh soát nhãn được lưu tại [test_labels.jpg](results/test_labels.jpg) và [train_labels.jpg](results/train_labels.jpg). Công cụ lọc box theo diện tích tối thiểu 144 pixel vuông, nên số box dùng để train/đánh giá có thể nhỏ hơn tổng số box thô trong XML.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 62.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.2 | 64.9 | 39.5 | 90.5 |
| synth_only | 32.9 | 37.3 | 28.5 | 95.5 |

Ở synth_only, domain gap bằng 95.5 − 32.9 = 62.6 điểm AP50. Trên ảnh thật, real_only cao hơn synth_only 19.3 điểm dù có ít ảnh train hơn. Synth_only có precision 83.3 nhưng recall chỉ 25.5 tại ngưỡng tin cậy 0.25: số dự đoán được giữ lại khá chính xác, nhưng nhiều vật thể bị bỏ sót.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), ô `r028` có chiếc xe màu bạc lớn bên phải được đánh dấu đỏ. Tệp dự đoán cho ảnh này không có dự đoán nào đạt confidence 0.25; dự đoán car gần vùng xe có confidence khoảng 0.082. Ảnh thật có bóng cây, vật che khuất và nhiều xe chồng lấp; những đặc điểm này khác với cảnh mô phỏng có bề mặt và ánh sáng dựng bằng simulator. Đây là một cách giải thích có thể cho lỗi, chưa phải kết luận nhân quả được kiểm chứng riêng.

## 3. Quá trình thử nghiệm

Các lượt giữ seed 0 và các tham số train chung để hạn chế thay đổi ngoài yếu tố đang khảo sát. Không dùng bộ lọc night/rain/fog hoặc danh sách exclude thủ công; ảnh synthetic được công cụ chọn theo count và seed. Vì vậy bằng chứng hiện tại đánh giá lượng ảnh trộn và augmentation, chưa đánh giá lợi ích của việc lọc chất lượng synthetic bằng mắt. Không sửa scripts/augment.py so với phiên bản trong repo trước khi nhập kết quả.

| Lượt | Giả thuyết và thay đổi | AP50 thật | Quyết định tiếp theo |
|---|---|---:|---|
| thu1 | Thêm 200 synthetic vào 30 ảnh thật để tăng độ đa dạng, không augmentation. | 50.2 | Giảm lượng synthetic vì thấp hơn real_only 2.0 điểm. |
| thu2 | Giảm synthetic từ 200 xuống 100 để hạn chế giảm chất lượng trên ảnh thật. | 51.9 | Giữ 100 synthetic để thử riêng phép lật ngang. |
| thu3 | Thêm fliplr=0.5 vào thu2 để đa dạng hướng vật thể. | 52.3 | Giữ lật ngang và thử đổi phong cách màu synthetic. |
| thu4 | Thêm offline style=hist, copies=1, apply_to=synth vào thu3. | 54.6 | Chọn theo AP50 thật cao nhất trong các lượt đã chạy. |

Giảm từ 200 xuống 100 synthetic làm AP50 person tăng từ 35.1 lên 38.2 và AP50 chung tăng 1.7 điểm. Thêm lật ngang làm AP50 chung tăng 0.4 điểm, chủ yếu ở car (65.5 lên 66.6), trong khi person giảm nhẹ 0.1 điểm. Mức thay đổi nhỏ này chưa đủ để khẳng định lật ngang cải thiện ổn định trên các seed khác.

Ở [thu3_batch.jpg](results/thu3_batch.jpg), chữ trên xe buýt trong một số ảnh bị đảo, phù hợp với phép lật ngang; các box người và xe trong các mẫu hiển thị vẫn đi cùng vật thể. Xe buýt không thuộc lớp car trong quy tắc lab, nên không yêu cầu box car cho chính xe buýt. Trong [thu4_batch.jpg](results/thu4_batch.jpg), ảnh `train-s-02-0007_c1.jpg` vẫn có box người tại vị trí người; tuy nhiên màu cây và nền đã bị đẩy mạnh. Box người tại `train-s-01-0009_c1.jpg` vẫn đúng vùng, nhưng nền đường cháy sáng và người có màu đỏ rất gắt.

[thu4_augmented.jpg](results/thu4_augmented.jpg) cho thấy phép histogram làm tăng tương phản và thay đổi mạnh sắc độ, đặc biệt ở cảnh đêm; có vùng đường sáng gắt và ám xanh. Hình học vật thể không đổi nhưng chi tiết thị giác có thể mất. Không thể coi mọi ảnh biến đổi là giống ảnh thật hơn chỉ vì điểm đánh giá tăng. Thu4 thêm 100 bản sao đổi màu, tổng cộng 230 ảnh; vì thế chênh lệch với thu3 bao gồm cả tác động của phong cách màu và việc tăng số mẫu, chưa tách được riêng từng tác động.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.2 | 64.9 | 39.5 | 54.7 | 71.4 | 90.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.9 | 37.3 | 28.5 | 25.5 | 83.3 | 95.5 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 54.6 | 68.6 | 40.7 | 53.3 | 74.5 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 52.3 | 66.6 | 38.1 | 54.0 | 74.0 | 99.7 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 51.9 | 65.5 | 38.2 | 54.7 | 78.1 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 50.2 | 65.3 | 35.1 | 52.6 | 72.7 | 100.0 |

Cấu hình đã chọn: thu4 (`experiments/thu4.json`). AP50 thật đạt 54.6, cao hơn real_only 2.4 điểm và thu3 2.3 điểm. So với baseline ảnh thật, AP50 car tăng 3.7 điểm và AP50 person tăng 1.2 điểm. Precision tăng 3.1 điểm, nhưng recall giảm 1.4 điểm; cấu hình này vẫn chưa giải quyết tốt các trường hợp bỏ sót. Kết quả cho thấy trộn nhiều synthetic đơn thuần chưa có lợi trong các lượt đã chạy, còn tổ hợp 100 synthetic, lật ngang và histogram cho điểm tốt nhất trên tập so cấu hình hiện tại.

Giới hạn chính là chỉ có 24 ảnh thật để vừa so sánh nhiều lượt vừa chọn cấu hình, nên có nguy cơ chọn theo đặc điểm riêng của tập này. Mỗi cấu hình mới chạy một seed, chưa có ước lượng độ biến động. Tăng số bản sao cũng làm thay đổi số batch mỗi epoch và lịch train thực tế dù cùng mục tiêu iterations. Do đó chưa thể suy rộng mức tăng 2.4 điểm sang tập chấm độc lập hoặc khẳng định histogram là nguyên nhân duy nhất. Bước kiểm chứng tiếp theo là nhiều seed và một tập đánh giá độc lập, đồng thời so với cấu hình tăng bản sao nhưng không đổi màu để tách tác động.
