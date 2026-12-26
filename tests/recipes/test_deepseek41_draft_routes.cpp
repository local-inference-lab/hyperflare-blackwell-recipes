// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "draft_routes.cuh"

using namespace tiered_moe;

template <typename T>
int evaluate(int rows, int batch, int depth) {
    std::vector<int> offsets(batch + 1);
    std::vector<T> bias(draft_experts);
    std::vector<T> logits(rows * draft_experts);
    std::vector<int> ids(rows * draft_picks);
    std::vector<T> selected(ids.size()), weights(ids.size());
    auto read = [](auto& buffer) {
        return fread(buffer.data(), sizeof(buffer[0]), buffer.size(), stdin) == buffer.size();
    };
    if (!read(offsets) || !read(bias) || !read(logits) || !read(ids)) return 1;

    std::array<bool, draft_experts> allowed{};
    for (int i = 0; i < batch * depth; ++i) {
        int row = prefix_row(offsets.data(), i, depth);
        if (row < 0) continue;
        for (int j = 0; j < draft_picks; ++j) {
            int e = ids[row * draft_picks + j];
            if (e >= 0) allowed.at(e) = true;
        }
    }
    for (int row = 0; row < rows; ++row) {
        int out = row * draft_picks;
        auto* scores = logits.data() + row * draft_experts;
        auto* picks = ids.data() + out;
        if (row >= offsets.back()) {
            std::fill_n(picks, draft_picks, -1);
        } else if (!in_prefix(offsets.data(), batch, row, depth)) {
            auto unused = allowed;
            for (int j = 0; j < draft_picks; ++j) {
                DraftChoice<T> choice{0, -1};
                for (int e = 0; e < draft_experts; ++e) {
                    if (unused[e]) choice.consider(DraftChoice<T>::activate(scores[e]) + bias[e], e);
                }
                picks[j] = choice.id;
                if (choice.id >= 0) unused[choice.id] = false;
            }
        }
        write_routes(scores, picks, T(1.5), true, selected.data() + out, picks, weights.data() + out);
    }
    fwrite(ids.data(), sizeof(int), ids.size(), stdout);
    fwrite(selected.data(), sizeof(T), ids.size(), stdout);
    fwrite(weights.data(), sizeof(T), ids.size(), stdout);
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int rows = std::atoi(argv[1]), batch = std::atoi(argv[2]), depth = std::atoi(argv[3]);
    return *argv[4] == '4' ? evaluate<float>(rows, batch, depth) : evaluate<double>(rows, batch, depth);
}
