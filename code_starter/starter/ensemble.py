# TODO: complete this file.
import numpy as np
import pandas as pd
from utils import (
    load_train_csv,
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
    sparse_matrix_evaluate
)
# Đảm bảo file matrix_factorization.py ở cùng thư mục
# và đã được hoàn thiện
try:
    from matrix_factorization import als, svd_reconstruct_hanu
except ImportError:
    print("LỖI: Không thể import 'als' và 'svd_reconstruct_hanu' từ matrix_factorization.py.")
    print("Hãy đảm bảo file matrix_factorization.py đã hoàn thiện và nằm cùng thư mục.")
    exit(1)


def load_all_data(base_path="./data"): #File data là con của starter
    """Tải tất cả các tệp dữ liệu cần thiết."""
    train_matrix = load_train_sparse(base_path).toarray()
    train_data_dict = load_train_csv(base_path) # Dữ liệu dạng dict cho ALS
    valid_data = load_valid_csv(base_path)
    test_data = load_public_test_csv(base_path)
    return train_matrix, train_data_dict, valid_data, test_data


def create_bagged_dict(train_data_dict):
    """
    Tạo một dictionary dữ liệu mới bằng cách bootstrapping (lấy mẫu có lặp lại)
    từ dictionary gốc.
    """
    num_obs = len(train_data_dict["user_id"])
    
    # Tạo các chỉ số (indices) mẫu có lặp lại
    sample_indices = np.random.choice(num_obs, size=num_obs, replace=True)
    
    # Xây dựng dictionary mới
    bagged_dict = {"user_id": [], "question_id": [], "is_correct": []}
    for idx in sample_indices:
        bagged_dict["user_id"].append(train_data_dict["user_id"][idx])
        bagged_dict["question_id"].append(train_data_dict["question_id"][idx])
        bagged_dict["is_correct"].append(train_data_dict["is_correct"][idx])
    
    return bagged_dict


def create_matrix_from_dict(data_dict, matrix_shape):
    """
    Tạo một ma trận đầy NaN từ một dictionary dữ liệu (dùng cho SVD).
    """
    matrix = np.full(matrix_shape, np.nan)
    for i in range(len(data_dict["user_id"])):
        u = data_dict["user_id"][i]
        q = data_dict["question_id"][i]
        c = data_dict["is_correct"][i]
        matrix[u, q] = c
    return matrix


def main():
    """
    Huấn luyện 3 mô hình base (ALS, SVD) trên 3 túi dữ liệu (bags)
    và lấy trung bình kết quả.
    """
    # !!! QUAN TRỌNG: ĐIỀN SIÊU THAM SỐ CỦA BẠN VÀO ĐÂY !!!
    # Thay thế các giá trị này bằng kết quả tốt nhất từ Part A, mục 3
    STUDENT_ID = "YOUR_STUDENT_ID"  # Thay ID của bạn
    BEST_SVD_K = 10                  # k tốt nhất bạn tìm được cho SVD
    BEST_ALS_K = 10                  # k tốt nhất bạn tìm được cho ALS
    BEST_ALS_LR = 0.01               # lr tốt nhất cho ALS
    BEST_ALS_LAMBDA = 0.1            # lambda tốt nhất cho ALS
    NUM_EPOCH = 30                   # Số epoch tốt nhất cho ALS
    # !!! --------------------------------------------- !!!

    # 1. Tải dữ liệu
    print("Đang tải dữ liệu...")
    train_matrix_full, train_data_dict, valid_data, test_data = load_all_data()
    matrix_shape = train_matrix_full.shape
    
    list_of_pred_matrices = []

    print("Bắt đầu huấn luyện Ensemble (Bagging với 3 mô hình MF)...")

    # --- Mô hình Base 1: ALS trên Bag 1 ---
    print("\n--- Training Model 1: ALS (Bag 1) ---")
    bag_1_dict = create_bagged_dict(train_data_dict)
    # Hàm ALS trả về ma trận dự đoán, losses, accuracies
    pred_matrix_1, _, _ = als(
        bag_1_dict, valid_data, train_matrix_full,
        k=BEST_ALS_K,
        lr=BEST_ALS_LR,
        num_iteration=NUM_EPOCH,
        lambda_=BEST_ALS_LAMBDA,
        student_id=f"{STUDENT_ID}_bag1"
    )
    list_of_pred_matrices.append(pred_matrix_1)
    print("Hoàn thành Model 1.")

    # --- Mô hình Base 2: SVD trên Bag 2 ---
    print("\n--- Training Model 2: SVD (Bag 2) ---")
    bag_2_dict = create_bagged_dict(train_data_dict)
    # SVD cần ma trận NaN, không phải dict
    bag_2_matrix = create_matrix_from_dict(bag_2_dict, matrix_shape)
    pred_matrix_2 = svd_reconstruct_hanu(bag_2_matrix, k=BEST_SVD_K)
    list_of_pred_matrices.append(pred_matrix_2)
    print("Hoàn thành Model 2.")

    # --- Mô hình Base 3: ALS trên Bag 3 ---
    print("\n--- Training Model 3: ALS (Bag 3) ---")
    bag_3_dict = create_bagged_dict(train_data_dict)
    pred_matrix_3, _, _ = als(
        bag_3_dict, valid_data, train_matrix_full,
        k=BEST_ALS_K,
        lr=BEST_ALS_LR,
        num_iteration=NUM_EPOCH,
        lambda_=BEST_ALS_LAMBDA,
        student_id=f"{STUDENT_ID}_bag3"
    )
    list_of_pred_matrices.append(pred_matrix_3)
    print("Hoàn thành Model 3.")

    # 4. Tính trung bình các dự đoán
    print("\nTổng hợp kết quả (Averaging)...")
    # Chuyển list các ma trận 2D thành một mảng 3D, sau đó tính trung bình dọc theo axis=0
    final_pred_matrix = np.mean(np.array(list_of_pred_matrices), axis=0)

    # 5. Đánh giá
    valid_acc = sparse_matrix_evaluate(valid_data, final_pred_matrix)
    test_acc = sparse_matrix_evaluate(test_data, final_pred_matrix)

    print("\n--- 🏁 KẾT QUẢ ENSEMBLE (2 ALS + 1 SVD) ---")
    print(f"   Validation Accuracy: {valid_acc:.4f}")
    print(f"   Test Accuracy:       {test_acc:.4f}")
    
    print("\nGiải thích quy trình (để đưa vào báo cáo):")
    print("1. Tạo 3 túi dữ liệu (bags) bằng cách lấy mẫu có lặp lại (bootstrap) từ train_data.")
    print("2. Huấn luyện 3 mô hình base (2 ALS, 1 SVD) trên 3 túi dữ liệu này.")
    print("3. Mỗi mô hình tạo ra một ma trận dự đoán (N_users x N_questions).")
    print("4. Lấy trung bình cộng của 3 ma trận dự đoán này để tạo ra ma trận ensemble cuối cùng.")
    print("5. Đánh giá ma trận cuối cùng trên tập validation và test.")

if __name__ == "__main__":
    main()
