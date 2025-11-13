# MLA Fall 2025 - Hanoi University
# Academic Integrity Declaration:
# I, [Student Name] ([Student ID]), declare that this code is my own original work.
# I have not copied or adapted code from any external repositories or previous years.
# Any sources or libraries used are explicitly cited below.

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm
from utils import (
    load_train_csv,
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
    sparse_matrix_evaluate,
)

def svd_reconstruct_hanu(matrix, k):
    """
    Given the matrix, perform SVD to reconstruct the matrix using the top k components.
    - Fill missing values (e.g., with column mean).
    - Center the matrix.
    - Perform SVD and reconstruct using k components.
    Returns: reconstructed matrix (n_users x n_questions).
    """
    ####################################################################
    # BẮT ĐẦU: LẤY TỪ FILE 2 (svd_reconstruct)
    ####################################################################
    # First, you need to fill in the missing values (NaN) to perform SVD.
    # Fill in the missing values using the average on the current item.
    new_matrix = matrix.copy()
    mask = np.isnan(new_matrix)
    masked_matrix = np.ma.masked_array(new_matrix, mask)
    item_means = np.mean(masked_matrix, axis=0)
    new_matrix = masked_matrix.filled(item_means)

    # Next, compute the average and subtract it.
    item_means = np.mean(new_matrix, axis=0)
    mu = np.tile(item_means, (new_matrix.shape[0], 1))
    new_matrix = new_matrix - mu

    # Perform SVD.
    Q, s, Ut = np.linalg.svd(new_matrix, full_matrices=False)
    s = np.diag(s)

    # Choose top k eigenvalues.
    s = s[0:k, 0:k]
    Q = Q[:, 0:k]
    Ut = Ut[0:k, :]
    s_root = sqrtm(s)

    # Reconstruct the matrix.
    reconst_matrix = np.dot(np.dot(Q, s_root), np.dot(s_root, Ut))
    reconst_matrix = reconst_matrix + mu
    return np.array(reconst_matrix)
    ####################################################################
    # KẾT THÚC CODE
    ####################################################################

def squared_error_loss(data, u, z, lambda_=0.0):
    """
    Compute squared-error loss WITH L2 regularization given the data.
    Returns: float (total loss)
    """
    # TODO: Implement regularized loss.
    # Loss = (1/2) sum_{(n,m)} (c_nm - u_n^T z_m)^2 + (lambda_/2)(||U||^2 + ||Z||^2)
    ####################################################################
    # BẮT ĐẦU: VIẾT MỚI (File 2 không có Regularization)
    ####################################################################
    loss = 0.
    # Data loss
    for i, u_id in enumerate(data["user_id"]):
        q_id = data["question_id"][i]
        c = data["is_correct"][i]
        prediction = np.dot(u[u_id], z[q_id])
        loss += (c - prediction) ** 2
    loss *= 0.5

    # Regularization loss
    reg_loss = (lambda_ / 2) * (np.sum(np.square(u)) + np.sum(np.square(z)))
    
    return loss + reg_loss
    ####################################################################
    # KẾT THÚC CODE
    ####################################################################

def update_u_z(train_data, lr, u, z, lambda_=0.0):
    """
    Perform a SGD update with L2 regularization.
    TODO:
    - Randomly pick an observed (user, question) pair.
    - Compute gradients including L2 terms and update u, z.
    Returns: updated u, z
    """
    ####################################################################
    # BẮT ĐẦU: VIẾT MỚI (File 2 không có Regularization và gradient)
    ####################################################################
    # Randomly pick an observed (user, question) pair.
    idx = np.random.randint(len(train_data["user_id"]))
    u_id = train_data["user_id"][idx]
    q_id = train_data["question_id"][idx]
    c = train_data["is_correct"][idx]

    u_n = u[u_id] # Vector latent của user
    z_m = z[q_id] # Vector latent của item

    # Compute error (scalar)
    error = c - np.dot(u_n, z_m)

    # Compute gradients (vector)
    # dL/du_n = -(c_nm - u_n^T z_m) * z_m + lambda_ * u_n
    # dL/dz_m = -(c_nm - u_n^T z_m) * u_n + lambda_ * z_m
    grad_u = -error * z_m + lambda_ * u_n
    grad_z = -error * u_n + lambda_ * z_m

    # Update u, z
    u[u_id] = u_n - lr * grad_u
    z[q_id] = z_m - lr * grad_z

    return u, z
    ####################################################################
    # KẾT THÚC CODE
    ####################################################################

def als(train_data, valid_data, train_matrix, k, lr, num_iteration, lambda_=0.01, student_id=""):
    """
    ALS with SGD and L2 regularization.
    TODO:
    - Initialize u, z.
    - For each iteration:
      * Call update_u_z (enough times to touch all observed entries).
      * Track and plot both training loss and validation accuracy (use valid_data).
    - Save results using student_id.
    Returns: predicted matrix (u @ z.T), training_losses, validation_accuracies
    """
    ####################################################################
    # BẮT ĐẦU: VIẾT MỚI (File 2 không có vòng lặp, plot, hay validation)
    ####################################################################
    # Initialize u, z
    num_users = train_matrix.shape[0]
    num_items = train_matrix.shape[1]
    u = np.random.uniform(low=0, high=1/np.sqrt(k), size=(num_users, k))
    z = np.random.uniform(low=0, high=1/np.sqrt(k), size=(num_items, k))

    num_observations = len(train_data["user_id"])
    train_losses = []
    val_accs = []

    for iter in range(num_iteration):
        # Perform SGD updates for all observed entries
        for _ in range(num_observations):
            u, z = update_u_z(train_data, lr, u, z, lambda_)

        # Track training loss
        train_loss = squared_error_loss(train_data, u, z, lambda_)
        train_losses.append(train_loss)

        # Track validation accuracy
        pred_matrix = u @ z.T
        val_acc = sparse_matrix_evaluate(valid_data, pred_matrix)
        val_accs.append(val_acc)
        
        if (iter + 1) % 5 == 0:
            print(f"Iter: {iter+1:3d} | Train Loss: {train_loss:7.2f} | Val Acc: {val_acc:.4f}")

    # Plotting learning curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_iteration + 1), train_losses)
    plt.title("Training Loss vs. Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Squared Error Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_iteration + 1), val_accs)
    plt.title("Validation Accuracy vs. Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.grid(True)
    
    plt.suptitle(f"ALS Learning Curves (k={k}, lr={lr}, lambda={lambda_})")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"mf_results_{student_id}_k{k}.png")
    # plt.show() # Tắt show() để chạy nhiều k không bị dừng

    return u @ z.T, train_losses, val_accs
    ####################################################################
    # KẾT THÚC CODE
    ####################################################################

def main():
    # SỬA ĐƯỜNG DẪN
    train_matrix = load_train_sparse("../data").toarray()
    train_data = load_train_csv("../data")
    val_data = load_valid_csv("../data")
    test_data = load_public_test_csv("../data")

    # Đặt thông tin sinh viên
    STUDENT_ID = "YOUR_STUDENT_ID" # <--- SỬA LẠI ID CỦA BẠN

    ####################################################################
    # SVD: Experiment with at least 5 k, report val accuracy, select best
    ####################################################################
    print("--- 1. Thử nghiệm SVD ---")
    svd_ks = [1, 5, 10, 15, 20]
    svd_accs = []
    
    for k in svd_ks:
        # Phải dùng .copy() vì SVD sẽ thay đổi matrix
        reconst_matrix = svd_reconstruct_hanu(train_matrix.copy(), k)
        acc = sparse_matrix_evaluate(val_data, reconst_matrix)
        svd_accs.append(acc)
        print(f"SVD k={k:2d}, Val Acc: {acc:.4f}")

    best_svd_idx = np.argmax(svd_accs)
    best_svd_k = svd_ks[best_svd_idx]
    best_svd_acc = svd_accs[best_svd_idx]
    print(f"-> SVD Tốt nhất: k={best_svd_k} (Val Acc: {best_svd_acc:.4f})")

    ####################################################################
    # ALS: Experiment with at least 5 k, report val accuracy, select best
    ####################################################################
    print("\n--- 2. Thử nghiệm ALS ---")
    
    # Thiết lập siêu tham số (Bạn phải tự tinh chỉnh các giá trị này)
    als_ks = [1, 5, 10, 15, 20] # Tối thiểu 5 giá trị k
    LR = 0.01
    NUM_ITERATION = 30
    LAMBDA = 0.1
    
    als_accs = []
    best_als_acc = -1
    best_als_k = -1

    for k in als_ks:
        print(f"\nĐang chạy ALS với k={k}...")
        pred_matrix, _, val_acc_history = als(
            train_data, val_data, train_matrix, k, LR, NUM_ITERATION, LAMBDA, STUDENT_ID
        )
        final_val_acc = val_acc_history[-1] # Lấy acc cuối cùng
        als_accs.append(final_val_acc)
        
        if final_val_acc > best_als_acc:
            best_als_acc = final_val_acc
            best_als_k = k

    print(f"\n-> ALS Tốt nhất: k={best_als_k} (Val Acc: {best_als_acc:.4f} với lambda={LAMBDA})")

    ####################################################################
    # Vẽ biểu đồ so sánh
    ####################################################################
    plt.figure(figsize=(10, 6))
    plt.plot(svd_ks, svd_accs, marker='o', linestyle='-', label='SVD')
    plt.plot(als_ks, als_accs, marker='x', linestyle='--', label=f'ALS (lambda={LAMBDA})')
    plt.title(f"SVD vs ALS (Student ID: {STUDENT_ID})")
    plt.xlabel("Số chiều latent (k)")
    plt.ylabel("Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"svd_vs_als_{STUDENT_ID}.png")
    print(f"\nĐã lưu biểu đồ so sánh vào 'svd_vs_als_{STUDENT_ID}.png'")
    
    ####################################################################
    # Reflection:
    # (Tự điền vào báo cáo của bạn)
    ####################################################################

    # Điền kết quả vào câu print cuối cùng
    print(f"\nSummary: With k={best_als_k} (ALS) and lambda={LAMBDA}, the best validation accuracy was {best_als_acc:.4f}. "
          f"Main plot saved as mf_results_{STUDENT_ID}_k*.png.")

if __name__ == "__main__":
    main()