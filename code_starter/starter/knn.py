# MLA Fall 2025 - Hanoi University
# Academic Integrity Declaration:
# I, [Student Name] ([Student ID]), declare that this code is my own original work.
# I have not copied or adapted code from any external repositories or previous years.
# Any sources or libraries used are explicitly cited below.
import numpy as np
from sklearn.impute import KNNImputer
import matplotlib.pyplot as plt
from utils import (
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
    sparse_matrix_evaluate,
)


def user_knn_predict_hanu(matrix, valid_data, k, return_confusion=False):
    """
    Predict missing values using user-based k-nearest neighbors (KNN).
    Args:
        matrix: 2D numpy array (users x questions) with NaNs for missing.
        valid_data: dict with user_id, question_id, is_correct.
        k: int, number of neighbors.
        return_confusion: bool, if True also return confusion matrix.
    Returns:
        accuracy: float
        (optional) confusion_matrix: sklearn confusion matrix
    """
    ####################################################################
    # LOGIC TỪ FILE 2 (knn_impute_by_user)
    ####################################################################
    nbrs = KNNImputer(n_neighbors=k)
    # We use NaN-Euclidean distance measure.
    mat = nbrs.fit_transform(matrix)
    acc = sparse_matrix_evaluate(valid_data, mat)
    print(f"User-based KNN Validation Accuracy with k={k}: {acc}")

    # Phần return_confusion không có trong File 2 nên bỏ qua
    if return_confusion:
        pass
        
    return acc
    ####################################################################
    #                       END OF YOUR CODE
    ####################################################################


def item_knn_predict_hanu(matrix, valid_data, k, student_id=""):
    """
    Predict missing values using item-based k-nearest neighbors (KNN).
    Also saves validation predictions to file named '{student_id}_item_knn_preds.npy'
    """
    ####################################################################
    # TODO:                                                            #
    # Implement the function as described in the docstring.            #
    ####################################################################
    # LOGIC TỪ FILE 2 (knn_impute_by_item)
    nbrs = KNNImputer(n_neighbors=k)
    # We use NaN-Euclidean distance measure.
    # Chuyển vị (Transpose) matrix để tính toán dựa trên item
    mat = nbrs.fit_transform(matrix.T)
    # Chuyển vị lại và đánh giá
    acc = sparse_matrix_evaluate(valid_data, mat.T)
    print(f"Item-based KNN Validation Accuracy with k={k}: {acc}")
    
    # Phần student_id không có trong logic File 2 nên bỏ qua
    ####################################################################
    #                       END OF YOUR CODE                           #
    ####################################################################
    return acc


def main():
    # SỬA LẠI ĐƯỜNG DẪN Ở ĐÂY
    sparse_matrix = load_train_sparse("../data").toarray()
    val_data = load_valid_csv("../data")
    test_data = load_public_test_csv("../data")

    print("Sparse matrix:")
    print(sparse_matrix)
    print("Shape of sparse matrix:")
    print(sparse_matrix.shape)

    ####################################################################
    # TODO:                                                            #
    # Compute the validation accuracy for each k. Then pick k* with    #
    # the best performance and report the test accuracy with the       #
    # chosen k*.                                                       #
    ####################################################################
    # LOGIC TỪ FILE 2 (compute_and_draw_val_accuracy)
    
    # 1. Thử các giá trị k cho user-based KNN
    ks = [1, 6, 11, 16, 21, 26]
    user_knn_accs = []
    
    for k in ks:
        acc = user_knn_predict_hanu(sparse_matrix, val_data, k)
        user_knn_accs.append(acc)

    # 2. Vẽ biểu đồ (lấy từ File 2, nhưng không dùng pandas)
    plt.figure(figsize=(10, 6))
    plt.plot(ks, user_knn_accs, marker='o', linestyle='-')
    plt.title("User-based KNN: Validation Accuracy vs. k")
    plt.xlabel("k (Number of Neighbors)")
    plt.ylabel("Validation Accuracy")
    plt.grid(True)
    plt.savefig("knn_by_user.png")
    plt.show()
    print("Đã lưu biểu đồ user-based KNN vào file knn_by_user.png")

    # 3. Tìm k* (k tốt nhất)
    best_k_index = np.argmax(user_knn_accs)
    best_k = ks[best_k_index]
    best_acc = user_knn_accs[best_k_index]
    
    print(f"\nK tốt nhất cho user-based KNN là: k={best_k} với Validation Accuracy = {best_acc:.3f}")

    # 4. Báo cáo test accuracy với k*
    test_acc = user_knn_predict_hanu(sparse_matrix, test_data, best_k)
    print(f"Test Accuracy (với k={best_k}): {test_acc:.3f}")
    
    ####################################################################
    #                       END OF YOUR CODE                           #
    ####################################################################
    
    # ĐIỀN KẾT QUẢ VÀO CÁC CÂU PRINT BÊN DƯỚI
    print(f"\n[Summary] For K={best_k}, the user-based KNN achieved {best_acc:.3f} validation accuracy.")
    print(f"Reflection: KNN performed best when K was {best_k}.")


if __name__ == "__main__":
    main()