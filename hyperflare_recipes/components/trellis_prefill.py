# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TrellisMX encoder storage shared by export planning and graph preparation."""

STRIPE = 32768
HIDDEN = 5120
ROUTES = 6


def layout(rows):
    """Byte lengths of the live encoder state, unrounded FC2 lanes and one tuned P8 stripe."""
    vector = rows * HIDDEN * 2
    scratch = (128 << 20) + min(rows, STRIPE) * (96 << 10)
    return 4 * vector, vector, vector, ROUTES * vector, scratch


class EncoderWorkspace:
    """One rank's disposable storage for serialized encoder and terminal prefills."""

    def __init__(self, rows, device):
        import torch

        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        if rows <= 0:
            raise ValueError("encoder workspace needs a positive row capacity")
        self.capacity = rows
        _, _, _, lanes, scratch = layout(rows)
        # Independent bases keep a tile update from covering unrelated live data.
        self.buffers = (
            persistent_empty((rows, 4, HIDDEN), torch.bfloat16, device),
            persistent_empty((rows, HIDDEN), torch.bfloat16, device),
            persistent_empty((rows, HIDDEN), torch.bfloat16, device),
            persistent_empty((lanes,), torch.uint8, device),
            persistent_empty((scratch,), torch.uint8, device),
        )
        for buffer in self.buffers:
            record_numeric_tensor(buffer)

    def views(self, rows):
        if not 0 < rows <= self.capacity:
            raise ValueError("prefill rows outside encoder workspace capacity")
        if rows == self.capacity:
            return self.buffers
        residual, hidden, routed, lanes, scratch = self.buffers
        _, _, _, lane_bytes, scratch_bytes = layout(rows)
        return residual[:rows], hidden[:rows], routed[:rows], lanes[:lane_bytes], scratch[:scratch_bytes]
