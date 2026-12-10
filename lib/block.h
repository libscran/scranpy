#ifndef UTILS_BLOCK_H
#define UTILS_BLOCK_H

#include <stdexcept>
#include <string>

#include "pybind11/pybind11.h"
#include "scran_blocks/scran_blocks.hpp"

typedef std::uint32_t Block;

inline void set_block_weight_policy(scran_blocks::WeightPolicy& val, const std::optional<std::string>& block_weight_policy) {
    if (block_weight_policy.has_value()) {
        if (*block_weight_policy == "none" || *block_weight_policy == "size") {
            val = scran_blocks::WeightPolicy::SIZE;
        } else if (*block_weight_policy == "equal") {
            val = scran_blocks::WeightPolicy::EQUAL;
        } else if (*block_weight_policy == "variable") {
            val = scran_blocks::WeightPolicy::VARIABLE;
        } else {
            throw std::runtime_error("unknown block weight policy '" + *block_weight_policy + "'");
        }
    }
}

inline void set_variable_block_weight(scran_blocks::VariableWeightParameters& val, const std::optional<pybind11::tuple>& variable_block_weight) {
    if (variable_block_weight.has_value()) {
        if (variable_block_weight->size() != 2) {
            throw std::runtime_error("'variable_block_weight' must be a tuple of length 2");
        }
        val.lower_bound = (*variable_block_weight)[0].cast<double>();
        val.upper_bound = (*variable_block_weight)[1].cast<double>();
    }
}

inline std::string report_block_weight_policy(const scran_blocks::WeightPolicy block_weight_policy) {
    if (block_weight_policy != scran_blocks::WeightPolicy::VARIABLE) {
        throw std::runtime_error("unexpected default for 'block_weight_policy'");
    } 
    return "variable";
}

inline pybind11::tuple report_variable_block_weight(const scran_blocks::VariableWeightParameters& variable_block_weight) {
    pybind11::tuple varweight(2);
    varweight[0] = variable_block_weight.lower_bound;
    varweight[1] = variable_block_weight.upper_bound;
    return varweight;
}

#endif
