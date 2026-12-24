# Optimizer trên R `trees`

**Bài toán** là dự đoán thể tích gỗ từ chiều cao và đường kính. Repo chạy GD, SGD, Mini-batch và AdaGrad trên cùng 31 cây để minh họa cách các thuật toán cập nhật trọng số.

## Dữ liệu

Một dòng trong [trees.csv](data/trees.csv) là một cây. Ví dụ, cây đầu tiên cao **70 feet**, đường kính **8,3 inch**, thể tích **10,3 feet khối**.

| Cột | Vai trò |
| --- | --- |
| `Height` | Chiều cao, ứng với trọng số `w₁` |
| `Girth` | Đường kính, ứng với `w₂` |
| `Volume` | Thể tích cần dự đoán |

Code đổi thang đo và trừ trung bình trước khi chạy hồi quy tuyến tính. Mini-batch và AdaGrad đọc đủ 31 cây theo hai nhóm **16 + 15**. [Nguồn dữ liệu R `trees`](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/trees.html)

## Hai hình nói gì?

| Quỹ đạo AdaGrad | Tốc độ học hiệu dụng |
| --- | --- |
| ![Quỹ đạo về gần hồng tâm](media/adagrad-trajectory.gif) | ![Tốc độ học của hai trọng số giảm dần](media/adagrad-learning-rate.gif) |
| Mỗi điểm là một cặp trọng số. Mỗi vòng cam là cùng mức loss. Hồng tâm là cặp trọng số có loss thấp nhất (OLS). | Trục ngang là lần cập nhật. Đường xanh là `w₁`, đường cam là `w₂`. Số ở dưới là tốc độ học tại bước đang chiếu. |
| [MP4 có thể tạm dừng](media/adagrad-trajectory.mp4) | [MP4 có thể tạm dừng](media/adagrad-learning-rate.mp4) |

**Khi trình bày:** “Cùng giữ tốc độ học gốc ở 0,10, nhưng tốc độ học hiệu dụng của hai trọng số giảm khác nhau vì AdaGrad tích lũy bình phương gradient riêng cho từng trọng số.” Biểu đồ bắt đầu ở bước 5 để cả hai đường dễ nhìn trên cùng thang đo. [Bài báo AdaGrad](https://www.jmlr.org/papers/v12/duchi11a.html)

## Chạy lại

```bash
python -m pip install -r requirements.txt notebook
python -m notebook optimizer_trees.ipynb
```

Chọn **Run All** trong [notebook](optimizer_trees.ipynb). Notebook gọi [code huấn luyện](experiment.py) rồi dùng [code dựng hình](make_assets.py) để tạo PNG, GIF, MP4 và CSV trong `build/`. Chạy từ terminal bằng `python make_assets.py --output build`.

[Nhật ký từng bước](media/adagrad-log.csv) · [So sánh kết quả bốn optimizer](media/optimizer-summary.csv)
