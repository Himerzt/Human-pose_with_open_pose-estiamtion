# Human Pose Estimation in Office using YOLO + OpenPose

Ứng dụng các mô hình Deep Learning tiên tiến như YOLO và OpenPose để phát hiện, trích xuất và phân loại tư thế người trong môi trường văn phòng. Hệ thống hỗ trợ theo dõi, phân tích tư thế và chuyển động để phục vụ các ứng dụng như giám sát an toàn, quản lý hành vi trong không gian làm việc.


## Dữ liệu, Kết quả và demo hình ảnh



Dữ liệu

<img src="https://drive.google.com/uc?export=view&id=1VqrgPBYq_jQlGVOrFNKNfqlHrTf_YY_D" width="580"/> <img src="https://drive.google.com/uc?export=view&id=1-D02IzR5-ZdE8mS5zu7FQkWy58pj3GDw" width="580"/> 
<img src="https://drive.google.com/uc?export=view&id=1rzo6fzmWq9KCXI41PI5fzcbdF7uUjuBe" width="580"/>

---

Kết quả model


<img src="https://drive.google.com/uc?export=view&id=1kSh_nbYNgj7txGe0c046hYK7OEXUBknw" width="580"/> <img src="https://drive.google.com/uc?export=view&id=1ZT1sbxMi5UX33YIqm04CZsRK24m-XWQV" width="580"/>

---

Kết quả demo


<img src="https://drive.google.com/uc?export=view&id=19r3CUWrMx7Ighd2QN6Cg7UiI5ais6_-s" width="580"/>


<img src="https://drive.google.com/uc?export=view&id=1poMGhtWMBdgsBR8g070a1WpvoZLUTDF1" width="200"/> <img src="https://drive.google.com/uc?export=view&id=1PH--VEp65QvewM7Jb2SO58LKiYFS4Y5y" width="150"/>
<img src="https://drive.google.com/uc?export=view&id=1GQBT5PRlx826p7rxBGXh27F9nWh6ceOJ" width="100"/>
<img src="https://drive.google.com/uc?export=view&id=1fUA-Y4ohrlzXmME5PnrsWEbw44bsuQ1-" width="120"/>

---

## Mục tiêu

- Ứng dụng các mô hình Deep Learning hiện đại (YOLO, OpenPose) để tối ưu hoá khả năng nhận diện tư thế người.
- Đảm bảo hệ thống có thể theo dõi, phân tích tư thế và chuyển động trong môi trường thực tế như văn phòng hoặc khu vực làm việc.
- Đánh giá hiệu quả và tính khả thi khi triển khai thực tế.
- Tìm hiểu những thiếu sót trong mô hình để đề xuất cải tiến và mở rộng ứng dụng trong tương lai.

---

## Phạm vi nghiên cứu

- **Đối tượng:** Người đang học tập và làm việc, tập trung vào phân tích tư thế trong môi trường văn phòng.
- **Phạm vi kỹ thuật:**
  - Sử dụng YOLO để phát hiện người trong ảnh/video.
  - Sử dụng OpenPose để trích xuất keypoints (điểm khớp) của từng người.
  - Kết hợp xử lý ảnh + dữ liệu keypoint + phân loại bằng mô hình deep learning.
- **Phạm vi kiểm tra:**
  - Kiểm tra mô hình trên dữ liệu test
  - Kiểm tra hoạt động với camera thực tế (real-time)

---

## Mô hình OpenPose và vai trò

**OpenPose** là một mô hình deep learning dùng để phát hiện các điểm khớp trên cơ thể người từ ảnh đầu vào như:
- Đầu: mũi, mắt, tai
- Thân trên: vai, khuỷu tay, cổ tay
- Thân dưới: hông, gối, mắt cá chân
- Các điểm khác: ngực giữa và lưng dưới

 Trong hệ thống này:
- YOLO phát hiện người trong khung hình
- OpenPose trích xuất keypoints từng người
- Các keypoints là đầu vào cho mô hình phân loại tư thế: đứng, ngồi đúng, ngồi sai, ngã

---

##  Dữ liệu sử dụng

Nguồn dữ liệu:
- **Edinburgh Office Monitoring Dataset**
- **Video cá nhân tự quay**

Sau tiền xử lý:

| Nhãn                           | Số ảnh | Số keypoints |
|--------------------------------|--------|--------------|
| Label 2.1 - Ngồi đúng        | 1450   | 1450         |
| Label 2.2 - Ngồi sai         | 1000   | 1000         |
| Label 1.0 - Ngã              | 1020   | 1020         |
| Label 4.0 - Khác             | 155    | 155          |

---

##  Tiền xử lý dữ liệu

Quy trình xử lý trước khi huấn luyện:

1. Phân tích và chọn lọc dữ liệu từ video
2. Dùng YOLO để phát hiện người và crop vùng người
3. Dùng OpenPose để trích xuất keypoints
4. Đánh nhãn thủ công (ngồi đúng, sai, ngã, v.v)
5. Thống kê, cân bằng dữ liệu giữa các lớp
6. Lưu ảnh và keypoints cho huấn luyện

---

##  Mô hình phân loại tư thế

**Kiến trúc tổng quát: mô hình kết hợp ảnh + keypoint**

```text
                         +------------------+
                         |      YOLO        | ---> Phát hiện người
                         +------------------+
                                   ↓
                          +-----------------+
                          |   OpenPose      | ---> Keypoints (75 chiều)
                          +-----------------+
                             ↓          ↓
                      +----------+  +-----------+
                      | Ảnh RGB  |  | Keypoints |
                      +----------+  +-----------+
                          ↓               ↓
                   MobileNetV2        MLP (Dense)
                          ↓               ↓
                        Concatenate → Dense layers → Softmax(4)

```

## Đặc điểm:
- Dữ liệu đầu vào gồm: ảnh RGB và vector keypoints (75 chiều)
- Ảnh được trích đặc trưng bằng MobileNetV2 (pretrained)
- Keypoints đi qua MLP (nhiều tầng Dense + Dropout + BatchNorm)
- Hai nhánh được nối lại → phân loại bằng Dense + Softmax



## Output:
+ Phân loại thành 4 lớp: Đứng, Ngồi đúng, Ngồi sai, Ngã


## Công nghệ sử dụng
- Python, NumPy, OpenCV
- YOLOv5 (object detection)
- OpenPose (pose estimation)
- Keras / TensorFlow (training)
- MobileNetV2 (feature extractor)



## Tác giả
- Nguyễn Quốc Huy
- Lê Quang Tuấn
