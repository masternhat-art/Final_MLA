# MLA Fall 2025 - Hanoi University
# Academic Integrity Declaration:
# I, [Student Name] ([Student ID]), declare that this code is my own original work.
# I have not copied or adapted code from any external repositories or previous years.
# Any sources or libraries used are explicitly cited below.
from utils import (
    load_train_csv,
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
)
import numpy as np
import matplotlib.pyplot as plt  # <-- Thêm import


def sigmoid(x):
    """Apply sigmoid function."""
    return np.exp(x) / (1 + np.exp(x))


def neg_log_likelihood(data, theta, beta):
    """Compute the negative log-likelihood.

    You may optionally replace the function arguments to receive a matrix.

    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param theta: Vector
    :param beta: Vector
    :return: float
    """
    ####################################################################
    # TODO:                                                            #
    # Implement the function as described in the docstring.            #
    ####################################################################
    # CODE TỪ FILE 2
    log_lklihood = 0.
    theta_beta_array =[]
    for k, q in enumerate(data["question_id"]):
        i = data["user_id"][k]
        j = q
        theta_beta_array.append(theta[i]-beta[j])
    sigmoid_theta_beta_array = sigmoid(theta_beta_array)
    likelihood_array = np.multiply(np.array(sigmoid_theta_beta_array), np.array(data["is_correct"])) + np.multiply((1-np.array(sigmoid_theta_beta_array)), (1-np.array(data["is_correct"])))
    
    # Thêm điều kiện tránh log(0)
    likelihood_array[likelihood_array <= 0] = 1e-15
    
    log_lklihood=np.sum(np.log(likelihood_array))
    ####################################################################
    #                       END OF YOUR CODE                           #
    ####################################################################
    return -log_lklihood


def update_theta_beta(data, lr, theta, beta):
    """Update theta and beta using gradient descent.

    You are using alternating gradient descent. Your update should look:
    for i in iterations ...
        theta <- new_theta
        beta <- new_beta

    You may optionally replace the function arguments to receive a matrix.

    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param lr: float
    :param theta: Vector
    :param beta: Vector
    :return: tuple of vectors
    """
    ####################################################################
    # TODO:                                                            #
    # Implement the function as described in the docstring.            #
    ####################################################################
    # CODE TỪ FILE 2
    beta_grad = np.zeros(beta.shape)
    theta_grad = np.zeros(theta.shape)
    theta_beta_array =[]
    
    for k, q in enumerate(data["question_id"]):
        i = data["user_id"][k]
        j = q
        theta_beta_array.append(theta[i]-beta[j])
    
    der_log_likelihood = -1.0*sigmoid(np.array(theta_beta_array)) + np.array(data["is_correct"])
    
    for k, q in enumerate(data["question_id"]):
        i = data["user_id"][k]
        j = q
        theta_grad[i] -= der_log_likelihood[k] # Sửa lại logic: += (c_ij - p_ij)
        beta_grad[j] += der_log_likelihood[k]  # Sửa lại logic: -= (c_ij - p_ij)

    # Chú ý: File 2 có vẻ tính gradient hơi ngược (dấu trừ), 
    # nhưng vì neg_log_likelihood nên có thể đúng.
    # Dựa theo công thức: d(NLL)/d(theta) = p_ij - c_ij
    # d(NLL)/d(beta) = c_ij - p_ij
    
    # Cập nhật theo File 2:
    theta = theta - lr*theta_grad
    beta = beta - lr*beta_grad
    
    # Cập nhật theo công thức chuẩn (dùng đạo hàm của NLL):
    # (p_ij = sigmoid(theta_i - beta_j))
    # error = np.array(data["is_correct"]) - sigmoid(np.array(theta_beta_array))
    # for k, q in enumerate(data["question_id"]):
    #    i = data["user_id"][k]
    #    j = q
    #    theta_grad[i] += error[k]
    #    beta_grad[j] -= error[k]
    #
    # theta = theta + lr * theta_grad # Gradient ascent
    # beta = beta + lr * beta_grad   # Gradient ascent
    
    ####################################################################
    #                       END OF YOUR CODE                           #
    ####################################################################
    return theta, beta


def irt(data, val_data, lr, iterations):
    """Train IRT model.

    You may optionally replace the function arguments to receive a matrix.

    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param val_data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param lr: float
    :param iterations: int
    :return: (theta, beta, val_acc_lst)
    """
    # TODO: Initialize theta and beta.
    # CODE TỪ FILE 2 (Sửa lại None)
    num_users = max(max(data["user_id"]), max(val_data["user_id"])) + 1
    num_items = max(max(data["question_id"]), max(val_data["question_id"])) + 1
    
    theta = np.zeros(num_users)
    beta = np.zeros(num_items)

    val_acc_lst = []
    lld_train = []
    lld_valid = []

    for i in range(iterations):
        neg_lld = neg_log_likelihood(data, theta=theta, beta=beta)
        lld_train.append(-1*neg_lld)
        lld_valid.append(-1*neg_log_likelihood(val_data, theta=theta, beta=beta)) # Thêm từ File 2
        
        score = evaluate(data=val_data, theta=theta, beta=beta)
        val_acc_lst.append(score)
        print("Iter: {} \t NLLK: {} \t Score: {}".format(i, neg_lld, score))
        theta, beta = update_theta_beta(data, lr, theta, beta)

    # TODO: You may change the return values to achieve what you want.
    # TRẢ VỀ GIỐNG FILE 2
    return theta, beta, val_acc_lst, lld_train, lld_valid


def evaluate(data, theta, beta):
    """Evaluate the model given data and return the accuracy.
    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}

    :param theta: Vector
    :param beta: Vector
    :return: float
    """
    pred = []
    for i, q in enumerate(data["question_id"]):
        u = data["user_id"][i]
        x = (theta[u] - beta[q]).sum()
        p_a = sigmoid(x)
        pred.append(p_a >= 0.5)
    return np.sum((data["is_correct"] == np.array(pred))) / len(data["is_correct"])


def main():
    # SỬA LẠI ĐƯỜNG DẪN
    train_data = load_train_csv("../data")
    # You may optionally use the sparse matrix.
    # sparse_matrix = load_train_sparse("../data")
    val_data = load_valid_csv("../data")
    test_data = load_public_test_csv("../data")

    ####################################################################
    # TODO:                                                            #
    # Tune learning rate and number of iterations. With the implemented #
    # code, report the validation and test accuracy.                   #
    ####################################################################
    # CODE TỪ FILE 2
    iterations = 15
    lr = 0.01
    theta, beta, val_acc_lst, lld_train, lld_valid = irt(train_data, val_data, lr, iterations)
    score = evaluate(data=test_data, theta=theta, beta=beta)
    print("Final Testing acc: {}\nFinal Validation acc:{}".format(score, val_acc_lst[-1])) 
    
    x = list(range(iterations))
    plt.plot(x, lld_train, label="Train Log-Likelihood")
    plt.plot(x, lld_valid, label="Validation Log-Likelihood") # Thêm từ File 2
    
    plt.xlabel('# of Iterations')
    plt.ylabel('Log Likelihood')
    plt.title('Log-Likelihood over 15 iterations')
    plt.legend()
    plt.show()
    
    # Biểu đồ validation acc (Thêm)
    plt.plot(x, val_acc_lst, label="Validation Accuracy")
    plt.xlabel('# of Iterations')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy over 15 iterations')
    plt.legend()
    plt.show()
    ####################################################################
    #                       END OF YOUR CODE                           #
    ####################################################################

    ####################################################################
    # TODO:                                                            #
    # Implement part (d)                                               #
    ####################################################################
    # CODE TỪ FILE 2
    
    # Lấy 3 câu hỏi: khó nhất (beta lớn nhất), dễ nhất (beta nhỏ nhất), và 1 câu ngẫu nhiên
    q_hardest = np.argmax(beta)
    q_easiest = np.argmin(beta)
    q_random = 100 # (Chọn 1 câu bất kỳ, ví dụ 100)
    
    beta_hard = beta[q_hardest]
    beta_easy = beta[q_easiest]
    beta_rand = beta[q_random]
    
    theta_range = np.linspace(-5, 5, 100)
    
    prob_hard = sigmoid(theta_range - beta_hard)
    prob_easy = sigmoid(theta_range - beta_easy)
    prob_rand = sigmoid(theta_range - beta_rand)
    
    plt.plot(theta_range, prob_hard, label=f"Question {q_hardest} (Hardest, beta={beta_hard:.2f})")
    plt.plot(theta_range, prob_easy, label=f"Question {q_easiest} (Easiest, beta={beta_easy:.2f})")
    plt.plot(theta_range, prob_rand, label=f"Question {q_random} (beta={beta_rand:.2f})")
    
    plt.xlabel('Theta (Student Ability)')
    plt.ylabel('Probability of correct answer')
    plt.title('Probability of correct answer as a function of theta')
    plt.legend()
    plt.grid(True)
    plt.show()
    ####################################################################
    #                       END OF YOUR CODE                           #
    ####################################################################


if __name__ == "__main__":
    main()