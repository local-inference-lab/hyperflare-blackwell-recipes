# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Use the active verification menu for grammar delivery."""

from ignition.cli import parse_args, preparation

from hyperflare_recipes.components.grammar_delivery import recipe_max_packed_rows
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig


def test_grammar_rows_for_bounded_draft_menu():
    # The 16-row menu has 28 rounds. A menu advertising each intermediate
    # draft depth would need 40, but this rank only advertises width eight.
    alias = "deepseek-v4.1-flash-1214"
    args = parse_args(
        [
            "export", alias, "--tp", "1", "--enable-offload", "--offload-only", "--max-concurrency", "16",
            "--mtp-draft-tokens", "7", "--speculative-token-capacity", "16",
            "--speculative-graph-budget", "28",
        ],
        recipes=recipes(),
    )
    params = preparation.resolve_parameters(resolve(alias), args)
    config = PreparationConfig(parameters=params, devices=(0,), draft_is_embedded=True)

    assert not config.packed_speculative_depths
    assert len(config.packed_speculative_shapes) == 28
    assert max(tokens for _, tokens in config.packed_speculative_shapes) == 16
    assert recipe_max_packed_rows(config.request_capacity, config) == 16
