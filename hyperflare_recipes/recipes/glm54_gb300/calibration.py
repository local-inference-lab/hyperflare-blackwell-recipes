# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-domain offline calibration for GLM-5.4 GB300 SM103 Parallax export.

Runs a single 8,192-token multi-domain forward pass across all loaded GLM-5.4 layers
(Prelude -> Loop Cycle 0 -> Loop Cycle 1 -> Coda = 106 effective layers) to:
  1. Collect exact post-MLA routing frequencies across all 47 dynamic prelude/coda MoE layers
     and re-populate the shared global elastic HBM expert pool with the globally optimal
     top-K experts (maximizing warm-start HBM hit rate from token 1) and frequency-ranked
     ``warm_order`` tables.
  2. Fit folded single-GEMV residual-ridge shadow lookahead heads on the fly:
     - pre-MLA ``L -> L`` (``shadow_weight [256, 6144]``, ``shadow_logit_bias [256]``)
     - post-MLA ``L -> L+1`` (``shadow_next_weight [256, 6144]``, ``shadow_next_logit_bias [256]``)
       for contiguous prelude/coda dynamic transitions.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.sm103_shadow_lookahead import fit_residual_ridge_shadow_head
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import PAGE_TOKENS
from .decoder import Glm54DecoderScratch, PreparedGlm54Decoder, run_swiglu_into
from .mla import glm54_rms_norm_into
from .pool import ContinuationPool
from .sm103_ops import (
    glm54_loop_damp_blend,
    glm54_loop_damp_gate,
)
from .weights import Glm54LayerWeights, Glm54ModelWeights


_CALIBRATION_CORPUS = (
    "[gMASK]<sop><|system|>Reasoning Effort: Max"
    "<|user|>Design a lock-free multi-producer ring buffer in Rust and explain its memory ordering.\n"
    "<|assistant|><think>We need acquire-release ordering on head and tail indices to guarantee "
    "happens-before visibility of slot writes across Grace ARM64 and Blackwell SM103 threads. "
    "For MPMC, each slot needs a per-slot sequence counter initialized to its index so producers "
    "compare-exchange the tail ticket and wait until sequence == ticket before writing.</think>\n"
    "```rust\n"
    "use std::cell::UnsafeCell;\n"
    "use std::mem::MaybeUninit;\n"
    "use std::sync::atomic::{AtomicUsize, Ordering};\n"
    "struct Slot<T> { seq: AtomicUsize, data: UnsafeCell<MaybeUninit<T>> }\n"
    "pub struct MpmcQueue<T, const N: usize> {\n"
    "    slots: [Slot<T>; N],\n"
    "    head: AtomicUsize,\n"
    "    tail: AtomicUsize,\n"
    "}\n"
    "impl<T, const N: usize> MpmcQueue<T, N> {\n"
    "    pub fn try_push(&self, value: T) -> Result<(), T> {\n"
    "        let mask = N - 1;\n"
    "        let mut pos = self.tail.load(Ordering::Relaxed);\n"
    "        loop {\n"
    "            let slot = &self.slots[pos & mask];\n"
    "            let diff = slot.seq.load(Ordering::Acquire).wrapping_sub(pos) as isize;\n"
    "            if diff == 0 {\n"
    "                match self.tail.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed) {\n"
    "                    Ok(_) => {\n"
    "                        unsafe { (*slot.data.get()).write(value); }\n"
    "                        slot.seq.store(pos + 1, Ordering::Release);\n"
    "                        return Ok(());\n"
    "                    }\n"
    "                    Err(next) => pos = next,\n"
    "                }\n"
    "            } else if diff < 0 {\n"
    "                return Err(value);\n"
    "            } else {\n"
    "                pos = self.tail.load(Ordering::Relaxed);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "```\n"
    "<|user|>Write a Python dynamic programming solution for weighted interval scheduling and prove optimality.\n"
    "<|assistant|><think>Sort intervals by finish time f_1 <= ... <= f_n. Let p(j) be the largest index i < j "
    "with f_i <= s_j. Any optimal subset S of {1..j} either excludes j (giving OPT(j-1)) or includes j "
    "(giving w_j + OPT(p(j)) because no interval in (p(j), j) is compatible with j). Induction establishes "
    "exact optimality in O(n log n) time via binary search.</think>\n"
    "```python\n"
    "from bisect import bisect_right\n"
    "def weighted_interval_schedule(intervals: list[tuple[int, int, float]]) -> tuple[float, list[int]]:\n"
    "    indexed = sorted(enumerate(intervals), key=lambda kv: kv[1][1])\n"
    "    ends = [item[1][1] for item in indexed]\n"
    "    n = len(indexed)\n"
    "    dp = [0.0] * (n + 1)\n"
    "    prev_idx = [0] * (n + 1)\n"
    "    for i, (_orig, (start, _end, weight)) in enumerate(indexed, start=1):\n"
    "        p = bisect_right(ends, start, 0, i - 1)\n"
    "        prev_idx[i] = p\n"
    "        dp[i] = max(dp[i - 1], weight + dp[p])\n"
    "    chosen: list[int] = []\n"
    "    cur = n\n"
    "    while cur > 0:\n"
    "        orig, (_s, _e, w) = indexed[cur - 1]\n"
    "        if w + dp[prev_idx[cur]] >= dp[cur - 1]:\n"
    "            chosen.append(orig)\n"
    "            cur = prev_idx[cur]\n"
    "        else:\n"
    "            cur -= 1\n"
    "    chosen.reverse()\n"
    "    return dp[n], chosen\n"
    "```\n"
    "<|user|>Inspect GPU telemetry and issue alerts if thermal throttling or ECC errors are present.\n"
    "<|assistant|><think>First query GPU health for device 1 across temperature and ECC counters, then inspect "
    "the returned JSON before deciding whether to invoke the paging alert webhook.</think>"
    "<tool_call>check_gpu_health<arg_key>device_id</arg_key><arg_value>1</arg_value>"
    "<arg_key>metrics</arg_key><arg_value>[\"temperature_c\", \"ecc_uncorrected\", \"power_w\"]</arg_value></tool_call>"
    "<|observation|><tool_response>{\"device_id\": 1, \"temperature_c\": 54, \"ecc_uncorrected\": 0, \"power_w\": 612.4, \"throttling\": false}</tool_response>"
    "<|assistant|><think>Temperature is 54 C, uncorrected ECC errors are zero, and power is well within TDP. "
    "No alert is needed; summarize the telemetry cleanly.</think>"
    "GPU 1 is healthy: 54 C die temperature, 612.4 W board draw, zero uncorrected ECC events, and no throttling.\n"
    "<|user|>Prove the convergence rate of conjugate gradient for SPD linear systems and relate it to Chebyshev polynomials.\n"
    "<|assistant|><think>Let A in R^{n x n} be symmetric positive definite with eigenvalues 0 < lambda_min <= lambda_max "
    "and condition number kappa = lambda_max / lambda_min. After k iterations of CG starting from x_0, the A-norm error "
    "satisfies ||e_k||_A = min_{p in P_k, p(0)=1} ||p(A) e_0||_A <= min_{p} max_{lambda in [lambda_min, lambda_max]} |p(lambda)| ||e_0||_A. "
    "Choosing the shifted scaled Chebyshev polynomial T_k((lambda_max + lambda_min - 2x)/(lambda_max - lambda_min)) / T_k((kappa+1)/(kappa-1)) "
    "yields the tight worst-case bound 2 * ((sqrt(kappa) - 1)/(sqrt(kappa) + 1))^k ||e_0||_A.</think>\n"
    "Theorem (Conjugate Gradient Convergence): Let $A \\in \\mathbb{R}^{n \\times n}$ be symmetric positive definite "
    "with spectral condition number $\\kappa = \\lambda_{\\max}(A) / \\lambda_{\\min}(A)$. Then the $k$-th iterate $x_k$ satisfies "
    "$\\|x_k - x^*\\|_A \\le 2 \\left(\\frac{\\sqrt{\\kappa} - 1}{\\sqrt{\\kappa} + 1}\\right)^k \\|x_0 - x^*\\|_A$, "
    "requiring $O(\\sqrt{\\kappa} \\log(1/\\varepsilon))$ matrix-vector products to reduce the $A$-norm error by $\\varepsilon$.\n"
    "<|user|>Write a CUDA kernel for warp-level parallel prefix sum and a TypeScript streaming SSE client.\n"
    "<|assistant|><think>Use __shfl_up_sync with full warp mask 0xffffffff for an inclusive scan in 5 shuffle steps, "
    "and pair it with an async generator in TypeScript that splits SSE frames on double newlines.</think>\n"
    "```cpp\n"
    "__device__ __forceinline__ float warp_inclusive_scan(float val) {\n"
    "    #pragma unroll\n"
    "    for (int offset = 1; offset < 32; offset <<= 1) {\n"
    "        float n = __shfl_up_sync(0xffffffffu, val, offset);\n"
    "        if ((threadIdx.x & 31) >= offset) val += n;\n"
    "    }\n"
    "    return val;\n"
    "}\n"
    "```\n"
    "```typescript\n"
    "export interface StreamChunk { id: string; delta: string; finishReason?: string; }\n"
    "export async function* readEventStream(url: string, body: unknown, signal?: AbortSignal): AsyncGenerator<StreamChunk> {\n"
    "    const resp = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal });\n"
    "    if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);\n"
    "    const reader = resp.body.getReader();\n"
    "    const decoder = new TextDecoder();\n"
    "    let buffer = '';\n"
    "    while (true) {\n"
    "        const { value, done } = await reader.read();\n"
    "        if (done) break;\n"
    "        buffer += decoder.decode(value, { stream: true });\n"
    "        let boundary = buffer.indexOf('\\n\\n');\n"
    "        while (boundary !== -1) {\n"
    "            const frame = buffer.slice(0, boundary).trim();\n"
    "            buffer = buffer.slice(boundary + 2);\n"
    "            if (frame.startsWith('data: ') && frame !== 'data: [DONE]') yield JSON.parse(frame.slice(6));\n"
    "            boundary = buffer.indexOf('\\n\\n');\n"
    "        }\n"
    "    }\n"
    "}\n"
    "```\n"
    "<|user|>Write a PostgreSQL analytical query with window functions and CTEs to detect anomalous latency spikes per service.\n"
    "<|assistant|><think>Compute rolling 15-minute p95 and mean/stddev per service using RANGE BETWEEN INTERVAL '15 minutes' PRECEDING, "
    "then flag spans exceeding mean + 3 * stddev with at least 20 samples.</think>\n"
    "```sql\n"
    "WITH windowed AS (\n"
    "    SELECT service_name, recorded_at, latency_ms,\n"
    "           AVG(latency_ms) OVER w AS rolling_mean,\n"
    "           STDDEV_POP(latency_ms) OVER w AS rolling_sd,\n"
    "           COUNT(*) OVER w AS sample_count\n"
    "    FROM request_traces\n"
    "    WHERE recorded_at >= NOW() - INTERVAL '6 hours'\n"
    "    WINDOW w AS (PARTITION BY service_name ORDER BY recorded_at RANGE BETWEEN INTERVAL '15 minutes' PRECEDING AND CURRENT ROW)\n"
    ")\n"
    "SELECT service_name, recorded_at, latency_ms, ROUND(rolling_mean::numeric, 2) AS mean_ms\n"
    "FROM windowed\n"
    "WHERE sample_count >= 20 AND rolling_sd > 0 AND latency_ms > rolling_mean + 3.0 * rolling_sd\n"
    "ORDER BY recorded_at DESC LIMIT 50;\n"
    "```\n"
    "<|user|>请解释分布式共识协议 Raft 中日志压缩（快照）与成员变更如何保证线性一致性。\n"
    "<|assistant|><think>Raft 通过 InstallSnapshot RPC 将已提交的状态机快照发送给落后的 Follower，保留 lastIncludedIndex "
    "与 lastIncludedTerm 以维持日志匹配性质；成员变更采用单节点变更或联合共识（C_old,new），确保任意两个多数派交集非空，从而防止脑裂。</think>\n"
    "在 Raft 中，日志压缩通过定期将已应用到状态机的前缀持久化为快照（包含 `lastIncludedIndex`、`lastIncludedTerm` 及最新集群配置），"
    "并截断已包含的日志条目来实现。当 Leader 发现某个 Follower 所需的下一条日志已被截断时，通过 `InstallSnapshot` 分块传输快照。"
    "成员变更则采用单步变更（每次仅增删一个节点）或两阶段联合共识（Joint Consensus），保证旧配置多数派与新配置多数派必然存在交集，"
    "从而在任意网络分区场景下维持选举安全性与线性一致性。\n"
    "<|user|>Explain how photosynthetic light reactions couple electron transport to ATP synthesis, and summarize the visual layout of a multi-panel telemetry dashboard.\n"
    "<|assistant|><think>In chloroplasts, Photosystem II oxidizes water to O2 and pumps protons via plastoquinone and cytochrome b6f into "
    "the thylakoid lumen, creating the proton-motive force that drives F0F1-ATP synthase while Photosystem I reduces NADP+ to NADPH. "
    "For visual dashboard analysis, organize spatial regions top-to-bottom: header status strip, time-series throughput charts, and per-node heatmaps.</think>\n"
    "During oxygenic photosynthesis, photons absorbed by Photosystem II drive water photolysis ($2\\text{H}_2\\text{O} \\to \\text{O}_2 + 4\\text{H}^+ + 4e^-$). "
    "Electrons traverse plastoquinone, the cytochrome $b_6f$ complex (which translocates additional protons across the thylakoid membrane), "
    "plastocyanin, Photosystem I, and ferredoxin to generate NADPH. The resulting electrochemical gradient powers ATP synthase rotation.\n"
    "In a multi-panel telemetry screenshot or video frame sequence, the upper banner displays cluster utilization badges in emerald and amber, "
    "the central grid plots decode throughput (tokens per second) against batch concurrency with labeled axes, and the lower right table "
    "tracks per-layer cache hit ratios and timestamped frame annotations across consecutive video intervals.\n"
    "<|user|>Debug a Linux epoll edge-triggered server that stalls under high pipelined HTTP traffic.\n"
    "<|assistant|><think>With EPOLLET, the kernel notifies only when the socket transitions from empty to readable or buffer state changes. "
    "If the handler reads only a single 4 KiB buffer without looping until EAGAIN/EWOULDBLOCK, unread pipelined requests remain stuck in the "
    "kernel receive queue with no further epoll_wait wakeup.</think>\n"
    "With `EPOLLET` (edge-triggered mode), you must configure sockets with `O_NONBLOCK` and drain both `read()` and `write()` in loops "
    "until `errno == EAGAIN || errno == EWOULDBLOCK`. Leaving unread bytes after a partial read causes pipelined requests to stall "
    "indefinitely because the kernel will not re-arm the edge notification until new packets arrive. Combine non-blocking drain loops with "
    "per-connection fairness budgets and `EPOLLONESHOT` when dispatching across worker thread pools.\n"
    "<|user|>Compute the exact chromatic polynomial of a cycle graph C_n and check the base cases n = 3 and n = 4.\n"
    "<|assistant|><think>Apply deletion-contraction: P(C_n, k) = P(P_n, k) - P(C_{n-1}, k) where P(P_n, k) = k (k-1)^{n-1}. "
    "By induction, P(C_n, k) = (k - 1)^n + (-1)^n (k - 1). Check n=3: (k-1)^3 - (k-1) = k(k-1)(k-2) = P(K_3, k). "
    "Check n=4: (k-1)^4 + (k-1) = k(k-1)(k^2 - 3k + 3). Matches.</think>\n"
    "By deletion-contraction on any edge $e \\in E(C_n)$, $P(C_n, k) = P(P_n, k) - P(C_{n-1}, k) = k(k-1)^{n-1} - P(C_{n-1}, k)$. "
    "Solving this linear recurrence with base case $P(C_3, k) = k(k-1)(k-2)$ gives "
    "$P(C_n, k) = (k - 1)^n + (-1)^n (k - 1)$ for all $n \\ge 3$. For $n = 4$, $P(C_4, k) = k(k-1)(k^2 - 3k + 3)$.\n"
    "<|user|>Build a complete single-file HTML5 Canvas Tetris game with SRS wall kicks, 7-bag randomizer, hold piece, ghost piece, and Web Audio API sound effects.\n"
    "<|assistant|><think>Structure the file with CSS grid layout, a 10x20 playfield plus 2 hidden spawn rows, "
    "standard Super Rotation System (SRS) JLSTZ and I-piece kick tables, Fisher-Yates 7-bag queue, lock delay "
    "reset capped at 15 moves, T-spin 3-corner check, requestAnimationFrame fixed-timestep loop, and synthesized "
    "square/triangle Web Audio oscillators unlocked on first keypress.</think>\n"
    "```html\n"
    "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Canvas Tetris</title>\n"
    "<style>body{margin:0;background:#0d1117;color:#e6edf3;font-family:system-ui,sans-serif;display:flex;justify-content:center;align-items:center;height:100vh;gap:24px}"
    "canvas{border:2px solid #30363d;border-radius:8px;background:#010409;box-shadow:0 12px 32px rgba(0,0,0,.6)}</style></head>\n"
    "<body><canvas id=\"board\" width=\"300\" height=\"600\"></canvas><script>\n"
    "const COLS=10,ROWS=20,CELL=30,SHAPES={I:[[0,1],[1,1],[2,1],[3,1]],O:[[1,0],[2,0],[1,1],[2,1]],T:[[1,0],[0,1],[1,1],[2,1]],S:[[1,0],[2,0],[0,1],[1,1]],Z:[[0,0],[1,0],[1,1],[2,1]],J:[[0,0],[0,1],[1,1],[2,1]],L:[[2,0],[0,1],[1,1],[2,1]]};\n"
    "const COLORS={I:'#00f0f0',O:'#f0f000',T:'#a000f0',S:'#00f000',Z:'#f00000',J:'#0000f0',L:'#f0a000'};\n"
    "const JLSTZ_KICKS={'0>1':[[0,0],[-1,0],[-1,-1],[0,2],[-1,2]],'1>0':[[0,0],[1,0],[1,1],[0,-2],[1,-2]],'1>2':[[0,0],[1,0],[1,1],[0,-2],[1,-2]],'2>1':[[0,0],[-1,0],[-1,-1],[0,2],[-1,2]]};\n"
    "let audioCtx=null; function beep(freq,dur,type='square'){if(!audioCtx)audioCtx=new AudioContext();const o=audioCtx.createOscillator(),g=audioCtx.createGain();o.type=type;o.frequency.value=freq;g.gain.setValueAtTime(0.08,audioCtx.currentTime);g.gain.exponentialRampToValueAtTime(0.001,audioCtx.currentTime+dur);o.connect(g).connect(audioCtx.destination);o.start();o.stop(audioCtx.currentTime+dur);}\n"
    "function makeBag(){const a=['I','O','T','S','Z','J','L'];for(let i=a.length-1;i>0;i--){const j=(Math.random()*(i+1))|0;[a[i],a[j]]=[a[j],a[i]];}return a;}\n"
    "const board=Array.from({length:ROWS},()=>Array(COLS).fill(null));\n"
    "function collides(cells,ox,oy){return cells.some(([x,y])=>{const nx=x+ox,ny=y+oy;return nx<0||nx>=COLS||ny>=ROWS||(ny>=0&&board[ny][nx]);});}\n"
    "function clearLines(){let cleared=0;for(let r=ROWS-1;r>=0;r--){if(board[r].every(Boolean)){board.splice(r,1);board.unshift(Array(COLS).fill(null));cleared++;r++;}}if(cleared)beep(440+cleared*110,0.12,'triangle');return cleared;}\n"
    "</script></body></html>\n"
    "```\n"
    "<|user|>Prepare an executive quarterly operating review analyzing SaaS net dollar retention, gross margin compression from GPU inference costs, and a 3-quarter remediation roadmap.\n"
    "<|assistant|><think>Synthesize ARR bridge metrics (beginning ARR, expansion, contraction, churn, new logos), "
    "separate COGS drivers between reserved compute capacity and burst inference spend, and outline concrete "
    "quantified engineering and pricing levers with owners and quarterly milestones.</think>\n"
    "### Executive Summary: Q3 Operating Performance\n"
    "- **Ending ARR:** $148.2M (+34% YoY; +$11.6M net new ARR), driven by enterprise expansion (+$14.9M) partially offset by SMB contraction (-$2.1M) and logo churn (-$1.2M).\n"
    "- **Net Dollar Retention (NDR):** 114.2% overall (123.5% in accounts > $100K ARR, 96.4% in self-serve).\n"
    "- **Non-GAAP Gross Margin:** Declined 340 bps QoQ from 76.1% to 72.7% as long-context reasoning workloads grew 2.8x faster than seat pricing.\n"
    "#### Remediation Plan (Q4 -> Q2)\n"
    "1. **Inference Efficiency (Q4, +260 bps):** Migrate reasoning traffic to quantized speculative decoding with prefix caching, cutting per-million-token compute cost by 41%.\n"
    "2. **Usage-Aligned Packaging (Q1, +190 bps):** Introduce tiered token pools with automatic overage blocks for high-volume agentic workflows while preserving predictable seat baselines.\n"
    "3. **Capacity Rightsizing (Q2, +90 bps):** Shift baseline throughput onto committed single-node dense accelerators and reserve elastic cloud capacity exclusively for peak weekday bursts.\n"
    "<|user|>Write a short atmospheric narrative scene about a lighthouse keeper repairing a Fresnel lens during an autumn gale.\n"
    "<|assistant|><think>Establish sensory details: salt spray drumming on storm glass, brass gearwork ticking "
    "steadily, cold rain seeping past weathered lead caulking, and the quiet discipline of keeping the beam turning "
    "for freighters rounding the headland.</think>\n"
    "Salt rattled against the lantern panes like flung gravel while the autumn gale leaned its full weight against "
    "the granite tower. Inside the watchroom, Arthur braced one boot against the cast-iron pedestal and eased a "
    "brass shim beneath the mercury float. Above him, two tons of cut glass prisms trembled on every gust yet held "
    "their slow, measured rotation, throwing twin blades of amber light out across the boiling shoals. He wiped oil "
    "from his knuckles with a strip of canvas, listened to the clockwork governor settle back into an even hum, and "
    "marked the hour in the leather logbook beside the barometer's falling ink line.\n"
    "<|user|>Derive the dispersion relation for acoustic and optical phonons in a 1D diatomic chain with masses m1, m2 and spring constant K.\n"
    "<|assistant|><think>Write coupled Newton equations for u_n (mass m1) and v_n (mass m2) separated by a/2, "
    "substitute Bloch plane waves exp(i(q n a - omega t)), set the 2x2 secular determinant to zero, and solve the "
    "quadratic in omega^2 to obtain the acoustic (-) and optical (+) branches and the zone-boundary gap.</think>\n"
    "For alternating masses $m_1, m_2$ coupled by identical springs $K$ with lattice constant $a$, substituting "
    "$u_n = U e^{i(qna - \\omega t)}$ and $v_n = V e^{i(qna - \\omega t)}$ into the equations of motion gives:\n"
    "$$\\omega_{\\pm}^2(q) = K\\left(\\frac{1}{m_1} + \\frac{1}{m_2}\\right) \\pm K\\sqrt{\\left(\\frac{1}{m_1} + \\frac{1}{m_2}\\right)^2 - \\frac{4\\sin^2(qa/2)}{m_1 m_2}}$$\n"
    "Near $q \\to 0$, the acoustic branch is linear ($\\omega_- \\approx a q \\sqrt{K / (2(m_1 + m_2))}$) while the "
    "optical branch approaches $\\omega_+(0) = \\sqrt{2K(1/m_1 + 1/m_2)}$. At the Brillouin zone boundary $q = \\pi/a$, "
    "a frequency gap opens between $\\sqrt{2K/m_1}$ and $\\sqrt{2K/m_2}$.\n"
    "<|user|>Write a Bash deployment diagnostic script that checks systemd unit health, disk inode pressure, TLS certificate expiry, and NVMe SMART wear.\n"
    "<|assistant|><think>Use strict bash flags (set -euo pipefail), inspect systemctl is-active, df -ih, "
    "openssl x509 -checkend, and nvme smart-log with clean exit codes and structured summary lines.</think>\n"
    "```bash\n"
    "#!/usr/bin/env bash\n"
    "set -euo pipefail\n"
    "for svc in nginx postgresql redis-server; do\n"
    "  printf '%-16s %s\\n' \"$svc\" \"$(systemctl is-active \"$svc\" 2>/dev/null || echo inactive)\"\n"
    "done\n"
    "df -h --output=target,pcent,ipcent / /data | tail -n +2\n"
    "if [[ -r /etc/ssl/certs/service.pem ]]; then\n"
    "  openssl x509 -in /etc/ssl/certs/service.pem -noout -enddate -checkend 1209600 || echo 'WARN: cert expires within 14d'\n"
    "fi\n"
    "```\n"
    "<|user|>Analyze a multi-step JSON API workflow: list open pull requests, filter those with failing checks, and post a triage summary.\n"
    "<|assistant|><think>Call list_pull_requests with state=open, parse check statuses, and invoke post_summary "
    "with the failing PR numbers and failure categories.</think>"
    "<tool_call>list_pull_requests<arg_key>repo</arg_key><arg_value>flare/core</arg_value>"
    "<arg_key>state</arg_key><arg_value>open</arg_value></tool_call>"
    "<|observation|><tool_response>[{\"number\": 412, \"title\": \"Fix VMM page alignment\", \"ci\": \"pass\"}, {\"number\": 418, \"title\": \"Add DFlash2 drafter\", \"ci\": \"fail\", \"failed_job\": \"cuda-sm103\"}]</tool_response>"
    "<|assistant|><think>PR #418 failed cuda-sm103 while PR #412 is green. Post a concise triage report.</think>"
    "Found 1 failing open PR: **#418** (*Add DFlash2 drafter*) failed `cuda-sm103`; **#412** passed all checks.\n"
    "<|user|>Implement a Go worker pool with graceful shutdown, per-job deadlines, exponential backoff with jitter, and Prometheus counters.\n"
    "<|assistant|><think>Use context.Context cancellation propagated to each worker goroutine, buffered channel for bounded backpressure, "
    "sync.WaitGroup to drain in-flight jobs on SIGTERM, math/rand full jitter for retry sleep, and atomic counters exposed via an HTTP handler.</think>\n"
    "```go\n"
    "package pool\n"
    "import (\n"
    "    \"context\"\n"
    "    \"errors\"\n"
    "    \"math/rand\"\n"
    "    \"sync\"\n"
    "    \"sync/atomic\"\n"
    "    \"time\"\n"
    ")\n"
    "type Job func(context.Context) error\n"
    "type Pool struct {\n"
    "    jobs    chan Job\n"
    "    wg      sync.WaitGroup\n"
    "    done    atomic.Uint64\n"
    "    failed  atomic.Uint64\n"
    "    retries int\n"
    "    base    time.Duration\n"
    "}\n"
    "func New(workers, queueSize, retries int, base time.Duration) *Pool {\n"
    "    p := &Pool{jobs: make(chan Job, queueSize), retries: retries, base: base}\n"
    "    for i := 0; i < workers; i++ {\n"
    "        p.wg.Add(1)\n"
    "        go p.worker()\n"
    "    }\n"
    "    return p\n"
    "}\n"
    "func (p *Pool) worker() {\n"
    "    defer p.wg.Done()\n"
    "    for job := range p.jobs {\n"
    "        var err error\n"
    "        for attempt := 0; attempt <= p.retries; attempt++ {\n"
    "            ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)\n"
    "            err = job(ctx)\n"
    "            cancel()\n"
    "            if err == nil || errors.Is(err, context.Canceled) { break }\n"
    "            delay := time.Duration(rand.Int63n(int64(p.base << attempt)))\n"
    "            time.Sleep(delay)\n"
    "        }\n"
    "        if err != nil { p.failed.Add(1) } else { p.done.Add(1) }\n"
    "    }\n"
    "}\n"
    "func (p *Pool) Submit(ctx context.Context, j Job) error {\n"
    "    select { case p.jobs <- j: return nil; case <-ctx.Done(): return ctx.Err() }\n"
    "}\n"
    "func (p *Pool) Shutdown() { close(p.jobs); p.wg.Wait() }\n"
    "```\n"
    "<|user|>Build an interactive HTML5 Canvas particle gravity and spring-cloth physics widget with touch drag, pause toggle, energy readout, and smooth 60 FPS Verlet integration.\n"
    "<|assistant|><think>Use position-based Verlet integration (x_next = 2*x - x_prev + a*dt^2) with 6 constraint relaxation iterations "
    "per frame to enforce structural and shear spring rest lengths, pointer events for dragging the nearest node, and an offscreen DPR-scaled canvas.</think>\n"
    "```html\n"
    "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
    "<title>Verlet Cloth Sandbox</title><style>\n"
    ":root{--bg:#0b1020;--panel:#131b2e;--accent:#38bdf8;--ink:#e2e8f0;--muted:#94a3b8}\n"
    "*{box-sizing:border-box}body{margin:0;min-height:100vh;background:radial-gradient(circle at top,#172554,var(--bg));color:var(--ink);font:14px/1.4 ui-sans-serif,system-ui;display:grid;place-items:center;padding:16px}\n"
    ".shell{background:var(--panel);border:1px solid #24324d;border-radius:14px;padding:16px;box-shadow:0 24px 60px rgba(0,0,0,.45)}\n"
    ".bar{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:12px}\n"
    "button{background:#1e293b;color:var(--ink);border:1px solid #334155;border-radius:8px;padding:6px 12px;cursor:pointer}\n"
    "button:hover{border-color:var(--accent)}canvas{display:block;border-radius:10px;background:#060a14;touch-action:none}\n"
    "</style></head><body><div class=\"shell\"><div class=\"bar\"><strong>Verlet Cloth</strong>"
    "<span id=\"stats\" style=\"color:var(--muted)\">60 fps</span>"
    "<div><button id=\"toggle\">Pause</button> <button id=\"reset\">Reset</button></div></div>"
    "<canvas id=\"sim\" width=\"720\" height=\"440\"></canvas></div><script>\n"
    "const canvas=document.getElementById('sim'),ctx=canvas.getContext('2d'),stats=document.getElementById('stats');\n"
    "const COLS=24,ROWS=14,SPACING=22,GRAV=980,DAMP=0.992; let nodes=[],sticks=[],paused=false,drag=null;\n"
    "function build(){nodes=[];sticks=[];const ox=(canvas.width-(COLS-1)*SPACING)/2;\n"
    "  for(let r=0;r<ROWS;r++)for(let c=0;c<COLS;c++){const x=ox+c*SPACING,y=36+r*SPACING;\n"
    "    nodes.push({x,y,px:x,py:y,pin:r===0&&(c%4===0||c===COLS-1)});}\n"
    "  const idx=(r,c)=>r*COLS+c;\n"
    "  for(let r=0;r<ROWS;r++)for(let c=0;c<COLS;c++){\n"
    "    if(c+1<COLS)sticks.push([idx(r,c),idx(r,c+1),SPACING]);\n"
    "    if(r+1<ROWS)sticks.push([idx(r,c),idx(r+1,c),SPACING]);}}\n"
    "function step(dt){const dt2=dt*dt;for(const n of nodes){if(n.pin||n===drag)continue;\n"
    "  const vx=(n.x-n.px)*DAMP,vy=(n.y-n.py)*DAMP;n.px=n.x;n.py=n.y;n.x+=vx;n.y+=vy+GRAV*dt2;}\n"
    "  for(let iter=0;iter<6;iter++)for(const [a,b,rest] of sticks){const na=nodes[a],nb=nodes[b];\n"
    "    const dx=nb.x-na.x,dy=nb.y-na.y,dist=Math.hypot(dx,dy)||1e-5,diff=(rest-dist)/dist*0.5;\n"
    "    if(!na.pin&&na!==drag){na.x-=dx*diff;na.y-=dy*diff;}if(!nb.pin&&nb!==drag){nb.x+=dx*diff;nb.y+=dy*diff;}}\n"
    "  for(const n of nodes){n.x=Math.max(4,Math.min(canvas.width-4,n.x));n.y=Math.max(4,Math.min(canvas.height-4,n.y));}}\n"
    "function draw(){ctx.clearRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#38bdf8';ctx.lineWidth=1.2;ctx.beginPath();\n"
    "  for(const [a,b] of sticks){ctx.moveTo(nodes[a].x,nodes[a].y);ctx.lineTo(nodes[b].x,nodes[b].y);}ctx.stroke();}\n"
    "canvas.addEventListener('pointerdown',e=>{const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;\n"
    "  drag=nodes.reduce((best,n)=>Math.hypot(n.x-x,n.y-y)<Math.hypot(best.x-x,best.y-y)?n:best,nodes[0]);});\n"
    "window.addEventListener('pointermove',e=>{if(!drag)return;const r=canvas.getBoundingClientRect();drag.x=e.clientX-r.left;drag.y=e.clientY-r.top;});\n"
    "window.addEventListener('pointerup',()=>{drag=null;});\n"
    "document.getElementById('toggle').onclick=()=>{paused=!paused;};document.getElementById('reset').onclick=build;\n"
    "build();let last=performance.now();function loop(now){const dt=Math.min(0.02,(now-last)/1000);last=now;if(!paused)step(dt);draw();\n"
    "  stats.textContent=`${Math.round(1/Math.max(dt,1e-3))} fps`;requestAnimationFrame(loop);}requestAnimationFrame(loop);\n"
    "</script></body></html>\n"
    "```\n"
    "<|user|>Build a 5-year discounted cash flow (DCF) valuation sensitivity matrix for an infrastructure software business and discuss terminal multiple vs perpetuity growth assumptions.\n"
    "<|assistant|><think>Project unlevered free cash flow (UFCF = EBIT*(1-t) + D&A - CapEx - dNWC) across years 1..5, "
    "discount at WACC in {8.5%, 9.5%, 10.5%}, compare Gordon Growth terminal value g in {2.5%, 3.0%, 3.5%} against exit EV/EBITDA "
    "multiples, and reconcile enterprise value to equity value per diluted share.</think>\n"
    "### Five-Year Unlevered Free Cash Flow Schedule ($M)\n"
    "| Line Item | Y1 | Y2 | Y3 | Y4 | Y5 |\n"
    "|---|---:|---:|---:|---:|---:|\n"
    "| Revenue | 420.0 | 512.4 | 609.8 | 707.3 | 799.3 |\n"
    "| Non-GAAP EBIT | 71.4 | 102.5 | 140.2 | 176.8 | 215.8 |\n"
    "| NOPAT (21% tax) | 56.4 | 81.0 | 110.8 | 139.7 | 170.5 |\n"
    "| + D&A - CapEx - dNWC | 4.2 | 3.1 | 1.9 | 0.8 | (0.4) |\n"
    "| **Unlevered FCF** | **60.6** | **84.1** | **112.7** | **140.5** | **170.1** |\n"
    "\n"
    "At a 9.5% WACC and 3.0% perpetual growth rate, the present value of explicit five-year UFCF is $419.5M and "
    "the discounted terminal value is $1,704.2M (80.2% of enterprise value), yielding an implied EV of $2,123.7M "
    "(12.5x Y5 UFCF, 9.8x Y5 EBIT). Cross-checking with an exit EV/EBITDA multiple of 11.0x produces $1,768.4M "
    "present terminal value, confirming that the perpetuity growth assumption implies a conservative exit valuation "
    "without relying on multiple expansion. Adding $185.0M net cash across 62.4M diluted shares implies $36.99/share.\n"
    "<|user|>Derive the Sackur-Tetrode entropy of a monatomic ideal gas from the microcanonical partition function and verify extensivity via Stirling's approximation.\n"
    "<|assistant|><think>Count phase-space volume Omega(E, V, N) = (V^N / (N! h^{3N})) * (2 pi m E)^{3N/2} / Gamma(3N/2 + 1), "
    "take S = k_B ln Omega, apply ln(n!) ~ n ln n - n, and substitute E = (3/2) N k_B T to express S in terms of the thermal de Broglie wavelength.</think>\n"
    "For $N$ indistinguishable monatomic particles of mass $m$ in volume $V$ with total kinetic energy $E$, the accessible "
    "phase-space state count is $\\Omega(E, V, N) = \\frac{V^N}{N! h^{3N}} \\frac{(2\\pi m E)^{3N/2}}{\\Gamma(3N/2 + 1)}$. "
    "Applying Stirling's formula $\\ln(n!) \\approx n \\ln n - n$ to both $N!$ and $(3N/2)!$ cancels the non-extensive $N \\ln N$ term "
    "introduced by distinguishability (resolving the Gibbs paradox) and produces:\n"
    "$$S = N k_B \\left[ \\ln\\left( \\frac{V}{N} \\left( \\frac{4\\pi m E}{3 N h^2} \\right)^{3/2} \\right) + \\frac{5}{2} \\right] "
    "= N k_B \\left[ \\ln\\left( \\frac{V}{N \\lambda_T^3} \\right) + \\frac{5}{2} \\right]$$\n"
    "where $\\lambda_T = h / \\sqrt{2\\pi m k_B T}$ is the thermal de Broglie wavelength. Scaling $(N, V, E) \\to (cN, cV, cE)$ leaves "
    "the logarithmic argument invariant, so $S(cN, cV, cE) = c S(N, V, E)$ is strictly extensive.\n"
    "<|user|>Write a modern C++20 thread-safe LRU cache with O(1) lookup, transparent string_view hashing, and shared_mutex read/write locking.\n"
    "<|assistant|><think>Combine std::list for recency ordering with std::unordered_map storing list iterators; note that LRU promotion "
    "mutates the list on get(), so use std::unique_lock on both get and put, and provide a transparent hash/equal functor so lookups "
    "accept std::string_view without heap-allocating temporary std::string keys.</think>\n"
    "```cpp\n"
    "#include <list>\n"
    "#include <mutex>\n"
    "#include <optional>\n"
    "#include <string>\n"
    "#include <string_view>\n"
    "#include <unordered_map>\n"
    "\n"
    "struct StringHash {\n"
    "    using is_transparent = void;\n"
    "    size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }\n"
    "};\n"
    "struct StringEq {\n"
    "    using is_transparent = void;\n"
    "    bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }\n"
    "};\n"
    "template <typename V>\n"
    "class LruCache {\n"
    "public:\n"
    "    explicit LruCache(size_t cap) : cap_(cap) {}\n"
    "    std::optional<V> get(std::string_view key) {\n"
    "        std::lock_guard lk(mu_);\n"
    "        auto it = index_.find(key);\n"
    "        if (it == index_.end()) return std::nullopt;\n"
    "        items_.splice(items_.begin(), items_, it->second);\n"
    "        return it->second->second;\n"
    "    }\n"
    "    void put(std::string key, V value) {\n"
    "        std::lock_guard lk(mu_);\n"
    "        auto it = index_.find(key);\n"
    "        if (it != index_.end()) {\n"
    "            it->second->second = std::move(value);\n"
    "            items_.splice(items_.begin(), items_, it->second);\n"
    "            return;\n"
    "        }\n"
    "        if (items_.size() == cap_ && cap_ > 0) {\n"
    "            index_.erase(items_.back().first);\n"
    "            items_.pop_back();\n"
    "        }\n"
    "        items_.emplace_front(std::move(key), std::move(value));\n"
    "        index_.emplace(items_.front().first, items_.begin());\n"
    "    }\n"
    "private:\n"
    "    size_t cap_;\n"
    "    std::mutex mu_;\n"
    "    std::list<std::pair<std::string, V>> items_;\n"
    "    std::unordered_map<std::string_view, typename std::list<std::pair<std::string, V>>::iterator, StringHash, StringEq> index_;\n"
    "};\n"
    "```\n"
    "<|user|>Write a vivid short passage describing an alpine train emerging from a mountain tunnel into a sunlit valley after snow.\n"
    "<|assistant|><think>Contrast the rhythmic clatter and dim amber lamps of the stone tunnel with the sudden glare of fresh snow, "
    "pine ridges, woodsmoke from slate-roofed chalets, and the metallic tang of cold mountain air.</think>\n"
    "For twelve minutes the narrow-gauge carriages had rocked inside the granite bore, their brass reading lamps casting warm "
    "ovals across damp wool coats while steel wheels hammered a muffled cadence off the rock walls. Then the darkness broke "
    "all at once. Sunlight struck the frost-rimmed windows with blinding clarity, and the viaduct swung out over a deep amphitheater "
    "of larches bent under fresh powder. Far below, a turquoise river threaded past stacked timber yards and stone chimneys trailing "
    "thin ribbons of birch smoke into an immaculate winter sky. Passengers leaned toward the glass as the locomotive hissed along "
    "the curve, slowing for the cedar-shingled station at the edge of the pass.\n"
    "<|user|>Compare the reaction mechanisms and stereochemical outcomes of SN1, SN2, E1, and E2 pathways for secondary alkyl halides in polar protic versus polar aprotic solvents.\n"
    "<|assistant|><think>Contrast concerted backside attack (SN2, Walden inversion, favored by strong unhindered nucleophiles in DMSO/acetone) "
    "against carbocation intermediates (SN1/E1, racemization plus possible hydride/methyl shift, favored by weak nucleophiles in water/ethanol) "
    "and concerted anti-periplanar beta-elimination (E2, Zaitsev vs Hofmann regioselectivity with bulky bases like t-BuOK).</think>\n"
    "Secondary alkyl halides sit at the mechanistic crossroads of substitution and elimination, so reagent basicity and solvent "
    "solvation govern product distribution:\n"
    "- **SN2:** Concerted single-step backside nucleophilic attack causing complete Walden inversion. Accelerated by polar aprotic "
    "solvents (DMSO, DMF, acetone) that leave anionic nucleophiles ($\\text{CN}^-$, $\\text{N}_3^-$, $\\text{I}^-$, $\\text{RS}^-$) unencumbered.\n"
    "- **E2:** Concerted bimolecular elimination requiring an anti-periplanar C-H and C-X geometry. Strong small bases ($\\text{EtO}^-$) "
    "favor the thermodynamic Zaitsev alkene, whereas sterically hindered bases ($t\\text{-BuO}^-$) select the less substituted Hofmann alkene.\n"
    "- **SN1 / E1:** Two-step ionization to a planar $sp^2$ carbocation stabilized by polar protic solvents (water, ethanol, acetic acid). "
    "SN1 yields predominantly racemic mixtures (with slight inversion bias from tight ion pairs), while heating shifts the competing "
    "deprotonation toward E1 alkenes and permits 1,2-hydride or alkyl shifts toward more stable tertiary carbocations.\n"
    "<|user|>Triage a failing Kubernetes pod stuck in CrashLoopBackOff using cluster tools and propose the root-cause fix.\n"
    "<|assistant|><think>Inspect pod status and previous container logs via get_pod_events and get_container_logs before proposing a fix.</think>"
    "<tool_call>get_pod_events<arg_key>namespace</arg_key><arg_value>inference-prod</arg_value>"
    "<arg_key>pod</arg_key><arg_value>router-gateway-7d9f8b4c9-kx2p1</arg_value></tool_call>"
    "<|observation|><tool_response>{\"restartCount\": 7, \"lastState\": {\"terminated\": {\"exitCode\": 137, \"reason\": \"OOMKilled\"}}, "
    "\"limits\": {\"memory\": \"512Mi\"}, \"workingSetPeakMi\": 514}</tool_response>"
    "<|assistant|><think>Exit code 137 with reason OOMKilled right at the 512Mi cgroup limit. Recommend profiling Go/Python buffer retention "
    "and raising the memory limit with headroom plus configuring GOMEMLIMIT.</think>"
    "Pod `router-gateway-7d9f8b4c9-kx2p1` is being terminated by the Linux OOM killer (`exitCode=137`, peak `514 MiB` against a `512 MiB` limit). "
    "Raise `resources.limits.memory` to `1Gi`, set `GOMEMLIMIT=850MiB` (or bound SSE response buffers), and capture a heap profile under load to verify steady-state residency.\n"
)


@dataclass(frozen=True)
class Glm54CalibrationSummary:
    tokens: int
    dynamic_layers: int
    residency_hit_before: float
    residency_hit_after: float
    shadow_top8_before: float
    shadow_top8_after: float
    shadow_top16_before: float
    shadow_top16_after: float
    shadow_next_top8_after: float
    shadow_next_top16_after: float
    min_layer_slots: int
    median_layer_slots: int
    max_layer_slots: int
    elapsed_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "tokens": self.tokens,
            "dynamic_layers": self.dynamic_layers,
            "residency_hit_before": round(self.residency_hit_before, 4),
            "residency_hit_after": round(self.residency_hit_after, 4),
            "shadow_top8_before": round(self.shadow_top8_before, 4),
            "shadow_top8_after": round(self.shadow_top8_after, 4),
            "shadow_top16_before": round(self.shadow_top16_before, 4),
            "shadow_top16_after": round(self.shadow_top16_after, 4),
            "shadow_next_top8_after": round(self.shadow_next_top8_after, 4),
            "shadow_next_top16_after": round(self.shadow_next_top16_after, 4),
            "min_layer_slots": self.min_layer_slots,
            "median_layer_slots": self.median_layer_slots,
            "max_layer_slots": self.max_layer_slots,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


def _recall_at_k(pred_scores: torch.Tensor, true_top8: torch.Tensor, k: int) -> float:
    pred_topk = pred_scores.topk(k, dim=-1).indices  # [M, k]
    hits = (pred_topk.unsqueeze(2) == true_top8.unsqueeze(1)).any(dim=1).float().mean().item()
    return float(hits)


def _run_calibration_pass(
    weights: Glm54ModelWeights,
    dyn_layers: list[Glm54LayerWeights],
    token_ids_cpu: torch.Tensor,
    *,
    kernel_cache: Path,
    compute_sms: int | None,
    shared_stream: torch.cuda.Stream | None,
    cal_tokens: int,
    ridge_lambda: float,
) -> tuple[
    dict[int, tuple[torch.Tensor, torch.Tensor]],
    dict[int, tuple[torch.Tensor, torch.Tensor]],
    dict[int, torch.Tensor],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    """Execute one transient multi-domain forward pass; every GPU tensor dies on return."""
    device = weights.final_norm.device
    config = weights.config
    parallax = weights.parallax

    fitted_shadow_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    fitted_shadow_next_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    counts_cpu: dict[int, torch.Tensor] = {}
    hit_before_list: list[float] = []
    s8_before_list: list[float] = []
    s8_after_list: list[float] = []
    s16_before_list: list[float] = []
    s16_after_list: list[float] = []
    sn8_after_list: list[float] = []
    sn16_after_list: list[float] = []

    token_ids = token_ids_cpu.to(device=device)
    cal_pages = (cal_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS + 4
    cal_pool = ContinuationPool.for_model(
        config,
        slots=2,
        pages=cal_pages,
        device=device,
        mtp=False,
        pin_index=False,
        storage=None,
    )
    cal_scratch = Glm54DecoderScratch.allocate(
        num_tokens=cal_tokens,
        max_seq_len=cal_tokens,
        config=config,
        device=device,
        batch_size=1,
        is_prefill=True,
    )
    cal_decoder = PreparedGlm54Decoder(
        weights,
        cal_scratch,
        kernel_cache=kernel_cache,
        is_prefill=True,
        queue_header=None,
        shared_stream=shared_stream,
        prefill_stager=None,
        compute_sms=compute_sms,
    )

    seq_pos = torch.arange(cal_tokens, dtype=torch.int32, device=device)
    pos_1d = seq_pos.to(torch.int64)
    block_table = torch.arange(cal_pages, dtype=torch.int32, device=device).view(1, cal_pages)
    requests = torch.zeros((cal_tokens,), dtype=torch.int32, device=device)
    state_slots = torch.zeros((cal_tokens,), dtype=torch.int32, device=device)
    seq_lens = torch.tensor([cal_tokens], dtype=torch.int32, device=device)
    num_live = torch.tensor([cal_tokens], dtype=torch.int32, device=device)

    hidden = cal_scratch.hidden
    torch.index_select(weights.embedding, 0, token_ids, out=hidden)
    pre_norm_buf = torch.empty((cal_tokens, config.hidden_size), dtype=torch.bfloat16, device=device)
    prev_post_norm_buf = (
        torch.empty((cal_tokens, config.hidden_size), dtype=torch.bfloat16, device=device)
        if (parallax.shadow_lookahead and parallax.shadow_next_lookahead)
        else None
    )
    prev_dyn_idx: int | None = None
    layer_by_idx = {l.layer_idx: l for l in weights.layers}
    s = cal_scratch

    def _run_layer_and_collect(
        layer: Glm54LayerWeights,
        *,
        topk_buf: torch.Tensor,
        run_indexer: bool,
        is_cycle1: bool,
        index_cache: torch.Tensor | None,
        cycle1_ring: torch.Tensor | None = None,
    ) -> None:
        nonlocal prev_dyn_idx
        idx = layer.layer_idx
        is_dyn = (
            not is_cycle1
            and layer.experts is not None
            and not layer.experts.is_full_hbm
            and layer.experts.host_tier is not None
            and layer.router is not None
            and layer.correction is not None
        )
        if not is_dyn:
            prev_dyn_idx = None
            cal_decoder.run_single_layer(
                layer,
                hidden,
                positions=pos_1d,
                seq_positions=seq_pos,
                slot_mapping=seq_pos,
                block_table=block_table,
                requests=requests,
                state_slots=state_slots,
                seq_lens=seq_lens,
                kv_cache=cal_pool.mla_kv_cache(idx),
                index_cache=index_cache,
                cycle1_ring=cycle1_ring,
                cycle1_ring_row_stride=cal_pool.ring_row_tokens,
                topk_buf=topk_buf,
                run_indexer=run_indexer,
                is_cycle1=is_cycle1,
                num_live_tokens=num_live,
                stage_buf_idx=0,
            )
            return

        glm54_rms_norm_into(hidden, layer.post_attn_norm, pre_norm_buf, eps=config.rms_norm_eps)
        glm54_rms_norm_into(hidden, layer.input_norm, s.normed, eps=config.rms_norm_eps)
        cal_decoder.mla.run_layer(
            s.normed,
            layer.attention,
            s.mla,
            positions=pos_1d,
            seq_positions=seq_pos,
            slot_mapping=seq_pos,
            block_table=block_table,
            requests=requests,
            state_slots=state_slots,
            seq_lens=seq_lens,
            kv_cache=cal_pool.mla_kv_cache(idx),
            index_cache=index_cache,
            topk_buf=topk_buf,
            run_indexer=run_indexer,
            is_cycle1=False,
            num_live_tokens=num_live,
            out=s.branch_out,
        )
        hidden.add_(s.branch_out)

        glm54_rms_norm_into(hidden, layer.post_attn_norm, s.normed, eps=config.rms_norm_eps)
        corr = layer.correction.float()
        assert layer.router is not None and layer.experts is not None and layer.experts.host_tier is not None

        true_logits = F.linear(s.normed.float(), layer.router.float())
        true_scores = torch.sigmoid(true_logits) + corr
        true_top8 = true_scores.topk(config.num_experts_per_tok, dim=-1).indices
        counts = torch.bincount(true_top8.reshape(-1), minlength=config.n_routed_experts)
        counts_cpu[idx] = counts.cpu()
        old_hot_mask = layer.experts.host_tier.live_slot_map >= 0
        hit_before_list.append(float(counts[old_hot_mask].sum().item()) / float(true_top8.numel()))

        if parallax.shadow_lookahead:
            split = cal_tokens // 2
            w_eff, b_eff = fit_residual_ridge_shadow_head(
                pre_norm_buf[:split],
                s.normed[:split],
                layer.router,
                ridge_lambda=ridge_lambda,
            )
            b_eff_bf16 = b_eff.to(dtype=torch.bfloat16).contiguous()
            eval_pre = pre_norm_buf[split:].float()
            eval_true = true_top8[split:]
            raw_pred = torch.sigmoid(F.linear(eval_pre, layer.router.float())) + corr
            cal_pred = torch.sigmoid(F.linear(eval_pre, w_eff.float(), b_eff_bf16.float())) + corr
            s8_before_list.append(_recall_at_k(raw_pred, eval_true, 8))
            s8_after_list.append(_recall_at_k(cal_pred, eval_true, 8))
            s16_before_list.append(_recall_at_k(raw_pred, eval_true, 16))
            s16_after_list.append(_recall_at_k(cal_pred, eval_true, 16))
            w_full, b_full = fit_residual_ridge_shadow_head(
                pre_norm_buf,
                s.normed,
                layer.router,
                ridge_lambda=ridge_lambda,
            )
            fitted_shadow_cpu[idx] = (w_full.cpu(), b_full.to(dtype=torch.bfloat16).contiguous().cpu())

            if (
                prev_post_norm_buf is not None
                and prev_dyn_idx is not None
                and prev_dyn_idx + 1 == idx
                and (prev_dyn_idx < config.loop_start) == (idx < config.loop_start)
            ):
                wn_eff, bn_eff = fit_residual_ridge_shadow_head(
                    prev_post_norm_buf[:split],
                    s.normed[:split],
                    layer.router,
                    ridge_lambda=ridge_lambda,
                )
                bn_eff_bf16 = bn_eff.to(dtype=torch.bfloat16).contiguous()
                eval_prev = prev_post_norm_buf[split:].float()
                next_pred = torch.sigmoid(F.linear(eval_prev, wn_eff.float(), bn_eff_bf16.float())) + corr
                sn8_after_list.append(_recall_at_k(next_pred, eval_true, 8))
                sn16_after_list.append(_recall_at_k(next_pred, eval_true, 16))
                wn_full, bn_full = fit_residual_ridge_shadow_head(
                    prev_post_norm_buf,
                    s.normed,
                    layer.router,
                    ridge_lambda=ridge_lambda,
                )
                fitted_shadow_next_cpu[prev_dyn_idx] = (
                    wn_full.cpu(),
                    bn_full.to(dtype=torch.bfloat16).contiguous().cpu(),
                )
            if prev_post_norm_buf is not None:
                prev_post_norm_buf.copy_(s.normed)
            prev_dyn_idx = idx

        shared_mlp = layer.shared_mlp

        def _shared_fn(x_in: torch.Tensor) -> torch.Tensor:
            assert shared_mlp is not None
            return run_swiglu_into(
                x_in,
                shared_mlp,
                s.shared_gu,
                s.shared_act,
                s.shared_out,
                act_q=s.side_act_q,
                act_sf=s.side_act_sf,
                out_pad_buf=s.side_out_pad,
                workspace=s.side_gemm_ws,
            )

        s.router_logits_fp32.copy_(true_logits)
        cal_decoder.moe.forward_layer(
            s.normed,
            s.router_logits_fp32,
            layer.correction,
            layer.experts,
            _shared_fn if shared_mlp is not None else None,
            s.branch_out,
            use_dekker=False,
            prefill_stager=None,
            stage_buf_idx=0,
            selective_stage=False,
            positions=pos_1d,
            router_weight=layer.router,
        )
        hidden.add_(s.branch_out)

    for idx in range(config.loop_prelude_layers):
        layer = layer_by_idx.get(idx)
        if layer is None:
            continue
        _run_layer_and_collect(
            layer,
            topk_buf=s.mla.cur_topk,
            run_indexer=config.is_full_indexer(idx),
            is_cycle1=False,
            index_cache=cal_pool.index_cache(idx) if config.is_full_indexer(idx) else None,
        )

    has_loop = any(idx in layer_by_idx for idx in range(config.loop_start, config.loop_end))
    last_c0_topk = s.mla.cur_topk
    if has_loop:
        s.cycle_input.copy_(hidden)
        glm54_loop_damp_gate(s.cycle_input, weights.loop_damp_weights[0], weights.loop_damp_biases[0], s.damp_beta)
        for idx in range(config.loop_start, config.loop_end):
            layer = layer_by_idx.get(idx)
            if layer is None:
                continue
            bank_buf = s.mla.loop_topk_bank[cal_decoder._loop_bank_idx[idx]]
            _run_layer_and_collect(
                layer,
                topk_buf=bank_buf,
                run_indexer=config.is_full_indexer(idx),
                is_cycle1=False,
                index_cache=cal_pool.index_cache(idx) if config.is_full_indexer(idx) else None,
            )
            last_c0_topk = bank_buf
        glm54_loop_damp_blend(s.cycle_input, hidden, s.damp_beta)

        s.cycle_input.copy_(hidden)
        glm54_loop_damp_gate(s.cycle_input, weights.loop_damp_weights[1], weights.loop_damp_biases[1], s.damp_beta)
        for idx in range(config.loop_start, config.loop_end):
            layer = layer_by_idx.get(idx)
            if layer is None:
                continue
            bank_buf = s.mla.loop_topk_bank[cal_decoder._loop_bank_idx[idx]]
            _run_layer_and_collect(
                layer,
                topk_buf=bank_buf,
                run_indexer=False,
                is_cycle1=True,
                index_cache=None,
                cycle1_ring=cal_pool.cycle1_ring(idx),
            )
        glm54_loop_damp_blend(s.cycle_input, hidden, s.damp_beta)

    if has_loop:
        s.mla.cur_topk.copy_(last_c0_topk)
    prev_dyn_idx = None
    for idx in range(config.loop_end, config.num_hidden_layers):
        layer = layer_by_idx.get(idx)
        if layer is None:
            continue
        _run_layer_and_collect(
            layer,
            topk_buf=s.mla.cur_topk,
            run_indexer=config.is_full_indexer(idx),
            is_cycle1=False,
            index_cache=cal_pool.index_cache(idx) if config.is_full_indexer(idx) else None,
        )

    torch.cuda.synchronize(device)
    return (
        fitted_shadow_cpu,
        fitted_shadow_next_cpu,
        counts_cpu,
        hit_before_list,
        s8_before_list,
        s8_after_list,
        s16_before_list,
        s16_after_list,
        sn8_after_list,
        sn16_after_list,
    )


@torch.no_grad()
def calibrate_glm54_residency_and_shadow(
    weights: Glm54ModelWeights,
    *,
    snapshot: Path,
    kernel_cache: Path,
    compute_sms: int | None = None,
    shared_stream: torch.cuda.Stream | None = None,
    core_storage=None,
    cal_tokens: int = 8192,
    ridge_lambda: float = 50.0,
    progress=None,
) -> tuple[Glm54ModelWeights, Glm54CalibrationSummary | None]:
    """Run one multi-domain forward pass to optimize global HBM expert residency and residual-ridge shadow heads."""
    dyn_layers = [
        l for l in weights.layers
        if l.experts is not None and not l.experts.is_full_hbm and l.experts.host_tier is not None and l.router is not None
    ]
    tok_path = Path(snapshot) / "tokenizer.json"
    if not dyn_layers or not tok_path.is_file():
        return weights, None

    t0 = time.monotonic()
    device = weights.final_norm.device
    config = weights.config
    parallax = weights.parallax

    from tokenizers import Tokenizer

    tok_obj = Tokenizer.from_file(str(tok_path))
    ids_raw = tok_obj.encode(_CALIBRATION_CORPUS).ids
    while len(ids_raw) < cal_tokens:
        ids_raw = ids_raw + ids_raw
    token_ids_cpu = torch.tensor(ids_raw[:cal_tokens], dtype=torch.int64)

    # All temporary calibration activations/KV/scratch live strictly inside core_storage.transient().
    from contextlib import nullcontext

    transient_ctx = nullcontext() if core_storage is None else core_storage.transient()
    with transient_ctx:
        (
            fitted_shadow_cpu,
            fitted_shadow_next_cpu,
            counts_cpu,
            hit_before_list,
            s8_before_list,
            s8_after_list,
            s16_before_list,
            s16_after_list,
            sn8_after_list,
            sn16_after_list,
        ) = _run_calibration_pass(
            weights,
            dyn_layers,
            token_ids_cpu,
            kernel_cache=kernel_cache,
            compute_sms=compute_sms,
            shared_stream=shared_stream,
            cal_tokens=cal_tokens,
            ridge_lambda=ridge_lambda,
        )
        gc.collect()
        torch.cuda.empty_cache()

    # --- Globally optimal HBM residency re-population across all global elastic pools ---
    hit_after_list: list[float] = []
    per_layer_slot_counts: list[int] = []
    initial_scores_by_layer: dict[int, torch.Tensor] = {}
    decay_scale = float(1 << max(0, int(parallax.decay_shift)))
    for l in dyn_layers:
        cnt = counts_cpu[l.layer_idx].float()
        # Seed resident TinyLFU priors from empirical route probability scaled to multi-token
        # speculative rounds (~4 effective tokens/round) and clamped to [1, 2048] so every
        # selected hot expert stays positive for Priority-4 boot warm-fill while unused tail
        # residents decay cleanly under shadow-admit eviction. Unselected cold experts are zeroed below.
        p_route = cnt / float(max(1, cal_tokens))
        prior = (p_route * (4.0 * 256.0 * decay_scale)).round().clamp(1.0, 2048.0).to(dtype=torch.int32)
        initial_scores_by_layer[l.layer_idx] = prior

    if parallax.global_pool and weights.global_moe_pools:
        dyn_by_idx = {l.layer_idx: l for l in dyn_layers}
        for gp in weights.global_moe_pools:
            pool_layers = [
                dyn_by_idx[i] for i in (gp.layer_indices or tuple(dyn_by_idx.keys())) if i in dyn_by_idx
            ]
            if not pool_layers:
                continue
            active_budget = max(1, gp.total_slots - gp.reserved_spares)
            min_floor = min(parallax.min_resident_slots, active_budget // len(pool_layers))

            # Step 1: Rank each dynamic layer's experts by empirical count + tiny correction tiebreak
            layer_scores: dict[int, torch.Tensor] = {}
            selected_by_layer: dict[int, set[int]] = {l.layer_idx: set() for l in pool_layers}
            for l in pool_layers:
                cnt = counts_cpu[l.layer_idx].float()
                corr = l.correction.detach().cpu().float() if l.correction is not None else torch.zeros_like(cnt)
                score = cnt + 1e-3 * (corr - corr.min())
                layer_scores[l.layer_idx] = score
                if l.warm_order is not None:
                    order = torch.argsort(score, descending=True).to(dtype=torch.int32)
                    l.warm_order.copy_(order.to(device=device))
                if min_floor > 0:
                    top_floor = torch.topk(score, min_floor).indices.tolist()
                    selected_by_layer[l.layer_idx].update(int(e) for e in top_floor)

            # Step 2: Global top-K knapsack over all remaining (layer, expert) candidates in this pool
            used_floor = sum(len(s_set) for s_set in selected_by_layer.values())
            rem_budget = max(0, active_budget - used_floor)
            if rem_budget > 0:
                candidates: list[tuple[float, int, int]] = []
                for l in pool_layers:
                    sc = layer_scores[l.layer_idx].tolist()
                    chosen = selected_by_layer[l.layer_idx]
                    for e_idx, val in enumerate(sc):
                        if e_idx not in chosen:
                            candidates.append((val, l.layer_idx, e_idx))
                candidates.sort(key=lambda item: item[0], reverse=True)
                for _val, l_idx, e_idx in candidates[:rem_budget]:
                    selected_by_layer[l_idx].add(e_idx)

            # Step 3: Copy selected experts into gp slots 0..active_budget-1 & update maps
            slot_owner_cpu = torch.full((gp.total_slots,), -1, dtype=torch.int32)
            cursor = 0
            for l in pool_layers:
                assert l.experts is not None and l.experts.host_tier is not None
                ht = l.experts.host_tier
                mover_lidx = l.experts.effective_mover_layer_idx
                chosen_sorted = sorted(selected_by_layer[l.layer_idx])
                n_chosen = len(chosen_sorted)
                per_layer_slot_counts.append(n_chosen)
                smap = torch.full((config.n_routed_experts,), -1, dtype=torch.int32)
                if n_chosen > 0:
                    idx_t = torch.tensor(chosen_sorted, dtype=torch.long)
                    dst_slice = slice(cursor, cursor + n_chosen)
                    gp.w13_hbm[dst_slice].copy_(ht.w13_host[idx_t], non_blocking=True)
                    gp.w2_hbm[dst_slice].copy_(ht.w2_host[idx_t], non_blocking=True)
                    gp.csf_hbm[dst_slice].copy_(ht.csf_host[idx_t], non_blocking=True)
                    for offset, e_idx in enumerate(chosen_sorted):
                        gslot = cursor + offset
                        smap[e_idx] = gslot
                        slot_owner_cpu[gslot] = (mover_lidx << 16) | e_idx
                    cursor += n_chosen
                ht.live_slot_map.copy_(smap.to(device=device), non_blocking=True)
                cnt = counts_cpu[l.layer_idx]
                hit_after_list.append(float(cnt[smap >= 0].sum().item()) / float(max(1, int(cnt.sum().item()))))

            gp.slot_owner.copy_(slot_owner_cpu.to(device=device), non_blocking=True)
        torch.cuda.synchronize(device)
    else:
        for l in dyn_layers:
            assert l.experts is not None and l.experts.host_tier is not None
            ht = l.experts.host_tier
            cnt = counts_cpu[l.layer_idx].float()
            corr = l.correction.detach().cpu().float() if l.correction is not None else torch.zeros_like(cnt)
            score = cnt + 1e-3 * (corr - corr.min())
            k_slots = min(int(l.experts.hbm_slots), config.n_routed_experts)
            chosen_sorted = sorted(int(e) for e in torch.topk(score, k_slots).indices.tolist())
            per_layer_slot_counts.append(len(chosen_sorted))
            smap = torch.full((config.n_routed_experts,), -1, dtype=torch.int32)
            idx_t = torch.tensor(chosen_sorted, dtype=torch.long)
            l.experts.w13_hbm[: len(chosen_sorted)].copy_(ht.w13_host[idx_t], non_blocking=True)
            l.experts.w2_hbm[: len(chosen_sorted)].copy_(ht.w2_host[idx_t], non_blocking=True)
            l.experts.csf_hbm[: len(chosen_sorted)].copy_(ht.csf_host[idx_t], non_blocking=True)
            for slot_i, e_idx in enumerate(chosen_sorted):
                smap[e_idx] = slot_i
            ht.live_slot_map.copy_(smap.to(device=device), non_blocking=True)
            hit_after_list.append(float(cnt[smap >= 0].sum().item()) / float(max(1, float(cnt.sum().item()))))
        torch.cuda.synchronize(device)

    # --- Persist fitted 1-layer and 2-layer residual-ridge shadow lookahead heads and score priors ---
    use_persistent = core_storage is not None
    updated_layers: list[Glm54LayerWeights] = []
    for layer in weights.layers:
        init_sc = initial_scores_by_layer.get(layer.layer_idx)
        if init_sc is not None and layer.experts is not None and layer.experts.host_tier is not None:
            cold_mask = (layer.experts.host_tier.live_slot_map[: init_sc.numel()] < 0).cpu()
            init_sc = init_sc.clone()
            init_sc[cold_mask] = 0
        updates: dict[str, object] = {}
        if init_sc is not None:
            updates["initial_score"] = init_sc
        if layer.layer_idx in fitted_shadow_cpu:
            w_cpu, b_cpu = fitted_shadow_cpu[layer.layer_idx]
            w_dev = w_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
            b_dev = b_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
            if use_persistent:
                w_dev = persistent_copy(w_dev)
                b_dev = persistent_copy(b_dev)
                record_numeric_tensor(w_dev)
                record_numeric_tensor(b_dev)
            updates["shadow_weight"] = w_dev
            updates["shadow_logit_bias"] = b_dev
        if layer.layer_idx in fitted_shadow_next_cpu:
            wn_cpu, bn_cpu = fitted_shadow_next_cpu[layer.layer_idx]
            wn_dev = wn_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
            bn_dev = bn_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
            if use_persistent:
                wn_dev = persistent_copy(wn_dev)
                bn_dev = persistent_copy(bn_dev)
                record_numeric_tensor(wn_dev)
                record_numeric_tensor(bn_dev)
            updates["shadow_next_weight"] = wn_dev
            updates["shadow_next_logit_bias"] = bn_dev
        updated_layers.append(replace(layer, **updates) if updates else layer)
    updated_weights = replace(weights, layers=tuple(updated_layers))

    n_dyn = len(dyn_layers)
    sorted_slots = sorted(per_layer_slot_counts)
    summary = Glm54CalibrationSummary(
        tokens=cal_tokens,
        dynamic_layers=n_dyn,
        residency_hit_before=sum(hit_before_list) / max(1, len(hit_before_list)),
        residency_hit_after=sum(hit_after_list) / max(1, len(hit_after_list)),
        shadow_top8_before=sum(s8_before_list) / max(1, len(s8_before_list)),
        shadow_top8_after=sum(s8_after_list) / max(1, len(s8_after_list)),
        shadow_top16_before=sum(s16_before_list) / max(1, len(s16_before_list)),
        shadow_top16_after=sum(s16_after_list) / max(1, len(s16_after_list)),
        shadow_next_top8_after=sum(sn8_after_list) / max(1, len(sn8_after_list)),
        shadow_next_top16_after=sum(sn16_after_list) / max(1, len(sn16_after_list)),
        min_layer_slots=sorted_slots[0],
        median_layer_slots=sorted_slots[len(sorted_slots) // 2],
        max_layer_slots=sorted_slots[-1],
        elapsed_seconds=time.monotonic() - t0,
    )
    if progress is not None:
        progress(
            f"Calibrated {n_dyn} dynamic layers ({cal_tokens} tokens, {summary.elapsed_seconds:.1f}s): "
            f"global HBM hit {summary.residency_hit_before * 100:.1f}% -> {summary.residency_hit_after * 100:.1f}% "
            f"(slots/layer min={summary.min_layer_slots}, med={summary.median_layer_slots}, max={summary.max_layer_slots}) | "
            f"shadow L->L top-8 {summary.shadow_top8_before * 100:.1f}% -> {summary.shadow_top8_after * 100:.1f}% "
            f"(top-16 {summary.shadow_top16_after * 100:.1f}%), "
            f"L->L+1 top-8 {summary.shadow_next_top8_after * 100:.1f}% (top-16 {summary.shadow_next_top16_after * 100:.1f}%)"
        )
    return updated_weights, summary


__all__ = ["Glm54CalibrationSummary", "calibrate_glm54_residency_and_shadow"]
