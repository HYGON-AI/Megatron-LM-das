# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0


def register_args(group):
    group.add_argument(
        '--gtp-shard-vocab', action='store_true',
        help='Use local GTP weight shards for GPT embedding and cross entropy.',
    )
    group.add_argument(
        '--gtp-shard-tied-vocab', action='store_true',
        help='Enable local GTP vocabulary operations only for tied input and output weights.',
    )
    group.add_argument(
        '--gtp-vocab-token-bound', type=int, default=0,
        help='Token capacity per GTP rank and microbatch, after CP and before SP. '
             'Use zero to negotiate the maximum across GTP ranks.',
    )
