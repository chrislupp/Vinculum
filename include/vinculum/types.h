#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Sparse>

namespace vinculum {

/// @brief Column-major sparse matrix type used for Jacobian blocks.
using SparseMat = Eigen::SparseMatrix<double, Eigen::ColMajor>;

/// @brief Dense vector type.
using DenseVec = Eigen::VectorXd;

/// @brief Dense matrix type.
using DenseMat = Eigen::MatrixXd;

/// @brief Callback for black-box adjoint solves.
/// Input: concatenated adjoint seeds at all outputs (size = total
/// output size). Output: concatenated adjoint contributions at all
/// inputs (size = total input size).
using AdjointCallback = std::function<DenseVec(const DenseVec&)>;

/// @brief Callback for black-box forward solves.
/// Input: concatenated tangent vectors at all inputs (size = total
/// input size). Output: concatenated tangent contributions at all
/// outputs (size = total output size).
using ForwardCallback = std::function<DenseVec(const DenseVec&)>;

/// @brief Internal representation of a variable (input or output).
struct VarInfo {
    std::string name;
    int size;
    size_t disc_idx;
    bool is_output;
};

/// @brief Internal representation of a connection between disciplines.
struct ConnectionInfo {
    size_t src_disc;
    size_t src_out_local;  // local index in source's output list
    size_t tgt_disc;
    size_t tgt_in_local;  // local index in target's input list
    size_t src_var_id;    // global var ID of source output
    size_t tgt_var_id;    // global var ID of target input
};

/// @brief Key for partial derivative storage.
struct PartialKey {
    size_t out_var_id;
    size_t in_var_id;

    bool operator<(const PartialKey& o) const {
        if (out_var_id != o.out_var_id) {
            return out_var_id < o.out_var_id;
        }
        return in_var_id < o.in_var_id;
    }

    bool operator==(const PartialKey& o) const {
        return out_var_id == o.out_var_id && in_var_id == o.in_var_id;
    }
};

}  // namespace vinculum
