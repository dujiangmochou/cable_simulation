# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable-specific kernels; unchanged functions and structs come from Newton.

Functions that call a changed Warp function are retained locally so their
compiled dependency graph uses the cable implementation.
"""

from __future__ import annotations

import warp as wp


@wp.func
def cable_dense_gemm(
    m: int,
    n: int,
    p: int,
    transpose_A: bool,
    transpose_B: bool,
    add_to_C: bool,
    A_start: int,
    B_start: int,
    C_start: int,
    A: wp.array[float],
    B: wp.array[float],
    # outputs
    C: wp.array[float],
):
    # multiply a `m x p` matrix A by a `p x n` matrix B to produce a `m x n` matrix C
    for i in range(m):
        for j in range(n):
            sum = float(0.0)
            for k in range(p):
                if transpose_A:
                    a_i = k * m + i
                else:
                    a_i = i * p + k
                if transpose_B:
                    b_j = j * p + k
                else:
                    b_j = k * n + j
                sum += A[A_start + a_i] * B[B_start + b_j]

            if add_to_C:
                C[C_start + i * n + j] += sum
            else:
                C[C_start + i * n + j] = sum


@wp.func_grad(cable_dense_gemm)
def adj_cable_dense_gemm(
    m: int,
    n: int,
    p: int,
    transpose_A: bool,
    transpose_B: bool,
    add_to_C: bool,
    A_start: int,
    B_start: int,
    C_start: int,
    A: wp.array[float],
    B: wp.array[float],
    C: wp.array[float],
):
    # dA = dC B^T and dB = A^T dC. Reduce each matrix entry before
    # accumulating its adjoint, rather than emitting two atomic adds for
    # every scalar product. Offsets and transposed storage remain independent.
    if not wp.adjoint[C]:
        return
    if wp.adjoint[A]:
        for i in range(m):
            for k in range(p):
                value = float(0.0)
                for j in range(n):
                    b_j = j * p + k if transpose_B else k * n + j
                    value += wp.adjoint[C][C_start + i * n + j] * B[B_start + b_j]
                a_i = k * m + i if transpose_A else i * p + k
                wp.atomic_add(wp.adjoint[A], A_start + a_i, value)
    if wp.adjoint[B]:
        for k in range(p):
            for j in range(n):
                value = float(0.0)
                for i in range(m):
                    a_i = k * m + i if transpose_A else i * p + k
                    value += A[A_start + a_i] * wp.adjoint[C][C_start + i * n + j]
                b_j = j * p + k if transpose_B else k * n + j
                wp.atomic_add(wp.adjoint[B], B_start + b_j, value)


@wp.func_replay(cable_dense_gemm)
def replay_cable_dense_gemm(
    m: int,
    n: int,
    p: int,
    transpose_A: bool,
    transpose_B: bool,
    add_to_C: bool,
    A_start: int,
    B_start: int,
    C_start: int,
    A: wp.array[float],
    B: wp.array[float],
    C: wp.array[float],
):
    # The custom VJP reads A, B and the output seed, not the primal C.
    # Replaying an additive product would also accumulate into C a second time.
    pass


# Preserve the extension's import name while giving Warp a distinct codegen key.
dense_gemm = cable_dense_gemm


@wp.kernel
def eval_dense_gemm_batched(
    m: wp.array[int],
    n: wp.array[int],
    p: wp.array[int],
    transpose_A: bool,
    transpose_B: bool,
    A_start: wp.array[int],
    B_start: wp.array[int],
    C_start: wp.array[int],
    A: wp.array[float],
    B: wp.array[float],
    C: wp.array[float],
):
    # on the CPU each thread computes the whole matrix multiply
    # on the GPU each block computes the multiply with one output per-thread
    batch = wp.tid()  # /kNumThreadsPerBlock;
    add_to_C = False

    dense_gemm(
        m[batch],
        n[batch],
        p[batch],
        transpose_A,
        transpose_B,
        add_to_C,
        A_start[batch],
        B_start[batch],
        C_start[batch],
        A,
        B,
        C,
    )


@wp.kernel
def eval_dense_gemm_parallel(
    m: wp.array[int],
    n: wp.array[int],
    p: wp.array[int],
    transpose_A: bool,
    transpose_B: bool,
    A_start: wp.array[int],
    B_start: wp.array[int],
    C_start: wp.array[int],
    A: wp.array[float],
    B: wp.array[float],
    C: wp.array[float],
):
    # One CUDA thread per output entry, also for batches of only one or two
    # articulations. Retain the serial dot-product order of dense_gemm().
    batch, entry = wp.tid()
    rows, cols, inner = m[batch], n[batch], p[batch]
    if entry < rows * cols:
        row, col = entry // cols, entry % cols
        value = float(0.0)
        for k in range(inner):
            ai = k * rows + row if transpose_A else row * inner + k
            bi = col * inner + k if transpose_B else k * cols + col
            value = value + A[A_start[batch] + ai] * B[B_start[batch] + bi]
        C[C_start[batch] + entry] = value
