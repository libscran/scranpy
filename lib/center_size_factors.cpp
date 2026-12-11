#include <stdexcept>
#include <cstdint>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/numpy.h"
#include "scran_norm/scran_norm.hpp"

#include "mattress.h"
#include "block.h"
#include "utils.h"

void center_size_factors(
    pybind11::array size_factors,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::string> mode
) {
    const auto ncells = size_factors.size();
    auto iptr = const_cast<double*>(check_numpy_vector<double>(size_factors));

    if (maybe_block.has_value()) {
        const auto& block = *maybe_block;
        if (!sanisizer::is_equal(block.size(), ncells)) {
            throw std::runtime_error("'block' must be the same length as the number of cells");
        }
        auto bptr = check_numpy_vector<Block>(block);

        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks should be provided if 'block' is specified");
        }

        scran_norm::CenterSizeFactorsBlockedOptions opt;
        opt.ignore_invalid = true;
        if (mode.has_value()) {
            if (*mode == "lowest") {
                opt.block_mode = scran_norm::CenterBlockMode::LOWEST;
            } else if (*mode == "per-block") {
                opt.block_mode = scran_norm::CenterBlockMode::PER_BLOCK;
            } else {
                throw std::runtime_error("unknown choice '" + *mode + "' for 'mode'");
            }
        }

        scran_norm::center_size_factors_blocked(ncells, iptr, bptr, *maybe_num_blocks, opt);

    } else {
        scran_norm::CenterSizeFactorsOptions opt;
        opt.ignore_invalid = true;
        scran_norm::center_size_factors(ncells, iptr, opt);
    }
}

pybind11::dict center_size_factors_defaults() {
    pybind11::dict output;
    scran_norm::CenterSizeFactorsBlockedOptions opt;
    if (opt.block_mode != scran_norm::CenterBlockMode::LOWEST) {
        throw std::runtime_error("unexpected mode default for 'center_size_factors'");
    } else {
        output["mode"] = "lowest";
    }
    return output;
}

void init_center_size_factors(pybind11::module& m) {
    m.def("center_size_factors", &center_size_factors);
    m.def("center_size_factors_defaults", &center_size_factors_defaults);
}
