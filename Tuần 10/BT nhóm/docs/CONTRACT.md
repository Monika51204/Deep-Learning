# CONTRACT KỸ THUẬT – QUY ƯỚC BẮT BUỘC

Contract này do nhóm trưởng ban hành trước khi chia việc. Tất cả thành viên phải triển khai theo đúng quy ước; không tự ý thay đổi mapping, tensor shape, split hoặc model interface. Nếu cần thay đổi, báo nhóm trưởng và cập nhật đồng bộ code, test, README, config.

## 1. FER2013 input
- CSV: `data/raw/fer2013.csv`
- Cột bắt buộc: `emotion`, `pixels`, `Usage`.
- `emotion`: integer 0..6, mapping cố định: 0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral.
- `pixels`: chuỗi 2304 số, reshape thành ảnh grayscale 48×48.
- `Usage`: giữ nguyên 3 split gốc `Training`, `PublicTest`, `PrivateTest`; không tự chia lại, không trộn.
- Không dùng PrivateTest để chọn kiến trúc, tuning hoặc early stopping.

## 2. Dataset / DataLoader contract
- Dataset item trả `(image, label)`.
- `image`: `torch.float32`, shape `[1,48,48]`, pixel scale `[0,1]`.
- `label`: `torch.long`, scalar trong `[0,6]`.
- Augmentation chỉ áp dụng cho Training; PublicTest và PrivateTest không augmentation.
- Train DataLoader shuffle=True; validation/test shuffle=False.

## 3. Model contract
- Tất cả model constructor nhận `num_classes=7`.
- Input: tensor float `[B,1,48,48]`.
- Output: raw logits `[B,7]`; tuyệt đối không softmax trong `forward()` khi dùng `CrossEntropyLoss`.
- Factory: `build_model(name, num_classes=7)`, tên hợp lệ: `small`, `medium`, `medium01`, `large`.
- Model phải chạy forward trên CPU với batch giả `torch.randn(2,1,48,48)`.

## 4. Training / checkpoint contract
- Loss: `torch.nn.CrossEntropyLoss`; optimizer baseline: Adam.
- Model selection và early stopping dựa trên PublicTest validation loss/metric.
- PrivateTest chỉ đánh giá cuối sau khi đã chốt model.
- Checkpoint tối thiểu gồm `model_state_dict`, `epoch`, `best_val_loss`, `config`, `model_name`.
- Mỗi run có seed, config, run ID; không ghi đè checkpoint/log của run khác.

## 5. Evaluation contract
- Báo cáo Accuracy, Macro Precision, Macro Recall, Macro-F1 và confusion matrix.
- Label order cố định 0..6 như mapping ở mục 1.
- Mọi bảng/biểu đồ trong báo cáo phải truy ngược được về checkpoint, CSV history và W&B run.

## 6. Naming / handoff
- Experiment: `EXPxx_<model>_<purpose>_seed<seed>`.
- History: `logs/experiments/EXPxx_<model>_<purpose>_seed<seed>_training_history.csv`.
- Checkpoint: `checkpoints/EXPxx_<model>_<purpose>_seed<seed>_best.pt`.
- Figure cuối: prefix `FINAL_`; EDA: prefix `EDA_`.
- W&B project: `fer2013-cnn-homework`; không commit API key.
