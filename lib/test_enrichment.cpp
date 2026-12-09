#include <vector>
#include <cstdint>
#include <stdexcept>
#include <cstddef>
#include <optional>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "phyper/phyper.hpp"
#include "subpar/subpar.hpp"
#include "sanisizer/sanisizer.hpp"

#include "utils.h"

typedef std::uint32_t Count;

pybind11::array test_enrichment(
    pybind11::array overlap,
    Count num_interest, 
    pybind11::array set_sizes,
    Count universe,
    std::optional<bool> log,
    int num_threads
) {
    const auto nsets = overlap.size();
    if (!sanisizer::is_equal(nsets, set_sizes.size())) {
        throw std::runtime_error("'overlap' and 'set_sizes' should have the same length");
    }

    phyper::Options opt;
    opt.upper_tail = true;
    set_optional(opt.log, log);

    auto output = sanisizer::create<pybind11::array_t<double> >(nsets);
    double* optr = static_cast<double*>(output.request().ptr); // avoid any python references inside the parallel section.
    auto olptr = check_numpy_vector<Count>(overlap);
    auto ssptr = check_numpy_vector<Count>(set_sizes);

    subpar::parallelize(num_threads, nsets, [&](int, I<decltype(nsets)> start, I<decltype(nsets)> length) {
        for (I<decltype(nsets)> s = start, end = start + length; s < end; ++s) {
            optr[s] = phyper::compute(
                olptr[s],
                ssptr[s],
                universe - ssptr[s],
                num_interest,
                opt
            );
        }
    });

    return output;
}

pybind11::dict test_enrichment_defaults() {
    pybind11::dict output;
    phyper::Options opt;
    output["log"] = opt.log;
    return output;
}

void init_test_enrichment(pybind11::module& m) {
    m.def("test_enrichment", &test_enrichment);
    m.def("test_enrichment_defaults", &test_enrichment_defaults);
}
