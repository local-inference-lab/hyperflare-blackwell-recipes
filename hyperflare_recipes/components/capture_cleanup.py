# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep native preparation owners alive until their capture streams drain."""

from ignition.preparation.capture import reset_captured_graphs


# Queued work can outlive the exception traceback. Only process exit releases these owners.
_undrained_preparations: list[tuple[object, ...]] = []


def reset_failed_preparation_graphs(graphs, *, device, owners, outer_cleanup: list[object] | None = None):
    """Transfer pending outer cleanup to process lifetime if the grouped reset fails."""
    try:
        reset_captured_graphs(graphs, drain_device=device)
    except BaseException:
        _undrained_preparations.append((graphs, owners, tuple(outer_cleanup or ())))
        if outer_cleanup:
            outer_cleanup.clear()
        raise
