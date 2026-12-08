#ifndef UTILS_H
#define UTILS_H

#include <type_traits>
#include <stdexcept>
#include <cstdint>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "sanisizer/sanisizer.hpp"

#include "mattress.h"

template<typename Input_>
using I = std::remove_reference_t<std::remove_cv_t<Input_> >;

template<typename Option_, typename Value_>
void set_optional(Option_& opt, const std::optional<Value_>& val) {
    if (val.has_value()) {
        opt = *val;
    }
}

template<typename Output_, typename Size_, typename Pointer_>
auto create_numpy_vector(Size_ size, Pointer_ ptr) {
    typedef pybind11::array_t<Output_> Vector;
    return pybind11::array_t<Output_>(
        sanisizer::cast<I<decltype(std::declval<Vector>().size())> >(size),
        ptr
    );
}

template<typename Output_, typename Rows_, typename Cols_>
auto create_numpy_matrix(Rows_ rows, Cols_ cols) {
    typedef pybind11::array_t<Output_, pybind11::array::f_style> Matrix;
    typedef I<decltype(std::declval<Matrix>().size())> Size;
    return Matrix({
        sanisizer::cast<Size>(rows),
        sanisizer::cast<Size>(cols)
    });
}

template<typename Expected_>
const Expected_* check_numpy_vector(const pybind11::array& x) {
    if (!x.dtype().is(pybind11::dtype::of<Expected_>())) {
        throw std::runtime_error("unexpected dtype for NumPy array");
    }
    auto flag = x.flags();
    if (!(flag & pybind11::array::c_style) || !(flag & pybind11::array::f_style)) {
        throw std::runtime_error("NumPy array contents should be contiguous");
    }
    auto req = x.request();
    if (req.shape.size() != 1) {
        throw std::runtime_error("NumPy array should be 1-dimensional");
    }
    return static_cast<const Expected_*>(req.ptr);
}

template<typename Expected_>
struct MatrixInfo {
    const Expected_* ptr;
    I<decltype(std::declval<pybind11::array>().request().shape[0])> nrow, ncol;
};

template<typename Expected_>
MatrixInfo<Expected_> check_column_major_matrix(const pybind11::array& x) {
    if (!x.dtype().is(pybind11::dtype::of<double>())) {
        throw std::runtime_error("unexpected dtype for a NumPy matrix");
    }
    if (!(x.flags() & pybind11::array::f_style)) {
        throw std::runtime_error("expected column-major layout for a NumPy matrix");
    }

    auto req = x.request();
    if (req.shape.size() != 2) {
        throw std::runtime_error("expected a 2-dimensional NumPy array");
    }

    MatrixInfo<Expected_> output;
    output.ptr = static_cast<const Expected_*>(req.ptr);
    output.nrow = req.shape[0];
    output.ncol = req.shape[1];
    return output;
}

#endif
