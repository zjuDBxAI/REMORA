#pragma once
#include <cstdint>
#include <stdexcept>
namespace ours {
struct MatrixView {
    const float* data=nullptr;
    uint64_t rows=0;
    uint32_t dim=0;
    const float* Row(uint64_t row) const {
        if(data==nullptr||row>=rows)throw std::out_of_range("matrix row is out of range");
        return data+row*static_cast<uint64_t>(dim);
    }
};
}
