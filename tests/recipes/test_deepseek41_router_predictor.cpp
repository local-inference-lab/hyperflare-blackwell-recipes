// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <vector>

#include "prefetch_policy.cuh"

using tiered_moe::RouterPolicy;

template <typename T>
int evaluate(int kind, int rows) {
    constexpr int experts = 384;
    const RouterPolicy policy{kind, 1.1};
    std::array<T, experts> scores, survival, sorted;
    survival.fill(1);
    for (int r = 0; r < rows; ++r) {
        if (fread(scores.data(), sizeof(T), experts, stdin) != experts) return 1;
        sorted = scores;
        std::sort(sorted.rbegin(), sorted.rend());
        T cut = RouterPolicy::midpoint(sorted[5], sorted[6]);
        fwrite(&cut, sizeof(T), 1, stdout);
        for (int e = 0; e < experts; ++e) {
            survival[e] *= T(1) - policy.probability(scores[e] - cut);
        }
    }
    std::vector<int> choices;
    for (int e = 0; e < experts; ++e) {
        T p = T(1) - survival[e];
        T protect = RouterPolicy::protect(p);
        fwrite(&p, sizeof(T), 1, stdout);
        fwrite(&protect, sizeof(T), 1, stdout);
        if (p >= T(policy.minimum())) choices.push_back(e);
    }
    std::sort(choices.begin(), choices.end(), [&](int a, int b) {
        return policy.prefer(T(1) - survival[a], a, T(1) - survival[b], b);
    });
    for (int i = 0; i < std::min(policy.budget(), int(choices.size())); ++i) {
        T expert = choices[i];
        fwrite(&expert, sizeof(T), 1, stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    if (RouterPolicy::protect(std::nextafter(0.3, 0.0)) || !RouterPolicy::protect(0.3)) return 3;
    RouterPolicy next{1, 1.1};
    if (next.minimum() != 0.85 || next.budget() != 1 || !next.prefer(1.0f, 7, 1.0f, 8)) return 4;
    double cut = (std::log(0.12 / 0.88) + 0.83) / 16.05;
    if (next.probability(cut - 1e-12) != 0 || next.probability(cut + 1e-12) < 0.12) return 5;
    int kind = std::atoi(argv[1]);
    int rows = std::atoi(argv[2]);
    return argv[3][0] == '4' ? evaluate<float>(kind, rows) : evaluate<double>(kind, rows);
}
