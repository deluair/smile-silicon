"""Reusable raw ARM64 machine-code XNU syscall runtime routines (zero libc, zero libm).

Direct macOS arm64 XNU BSD kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197), SYS_ftruncate (201),
    SYS_stat64 (338), SYS_fstat64 (339).

Hardened I/O guarantees:
  1. Private immutable input snapshot: reads input via `SYS_open(O_RDONLY)` ->
     `SYS_fstat64` -> `SYS_mmap(MAP_PRIVATE | MAP_ANON)` -> EINTR/partial-read-safe
     `SYS_read` loop -> `SYS_close`. Zero file-backed mutable-mmap TOCTOU or SIGBUS.
  2. TOCTOU-free output writer: opens output WITHOUT `O_TRUNC` (`O_WRONLY | O_CREAT`),
     runs `SYS_fstat64` on the opened descriptor (failing closed on error), verifies
     `(st_dev, st_ino)` != input's saved `(st_dev, st_ino)` (exiting 7 without
     truncating on alias), then calls `SYS_ftruncate(fd_out, 0)`, writes in an
     EINTR/partial-write-safe loop, and checks `SYS_close(fd_out)` for errors!
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.protocol import (
    EXIT_ALIAS_ERR,
    EXIT_IO_READ,
    EXIT_IO_WRITE,
    EXIT_MMAP_FAIL,
    MAX_INPUT_BYTES,
)

SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_STAT64 = 338
SYS_FSTAT64 = 339

EINTR = 4

PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT = 0x0201  # O_WRONLY (0x1) | O_CREAT (0x200) — intentionally NO O_TRUNC
FILE_MODE_644 = 0o644

# macOS arm64 `struct stat` layout (144 bytes, verified via clang offsetof):
STAT_SIZE = 144
STAT_OFF_DEV = 0     # dev_t (4 bytes)
STAT_OFF_INO = 8     # ino_t (8 bytes)
STAT_OFF_SIZE = 96   # off_t (8 bytes)


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_mmap_anon(
    asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = EXIT_MMAP_FAIL
) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap.

    Clobbers x0-x5, x16. Exits with `err_code` if carry flag is set.
    """
    if size_reg != 1:
        asm.mov(1, size_reg)
    asm.movz(0, 0)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_read_private_input_subroutine(
    asm: Arm64Asm, fn_label: str = "_read_private_input"
) -> None:
    """Open input O_RDONLY, fstat64 for size + (st_dev, st_ino), early-check alias,
    allocate private MAP_ANON buffer, read exact bytes in EINTR/partial-read loop, close fd.

    Input:  x0 = in_path_ptr, x1 = out_path_ptr, x2 = min_size, x3 = dev_ino_out_ptr (16B)
    Output: x0 = buf_ptr (private MAP_ANON copy), x1 = file_size;
            writes [x3+0]=st_dev (u64), [x3+8]=st_ino (u64).
    Preserves x19-x28, FP, LR.
    Exit codes:
      2 (EXIT_IO_READ)   = open / fstat64 / size < min_size / size > MAX_INPUT_BYTES / short read
      6 (EXIT_MMAP_FAIL) = anonymous buffer allocation failure
      7 (EXIT_ALIAS_ERR) = static input == output aliasing detected (authoritative TOCTOU-free
                           check also runs on opened fd_out before ftruncate in _write_file)
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 352)  # [SP, #16..159] = st_in, [SP, #176..319] = st_out, [SP, #320..335] = saved

    asm.mov(14, 0)  # x14 = in_path_ptr
    asm.mov(9, 1)   # x9  = out_path_ptr
    asm.mov(10, 2)  # x10 = min_size
    asm.mov(15, 3)  # x15 = dev_ino_out_ptr

    # fd = open(in_path, O_RDONLY, 0) with EINTR retry
    open_retry = f"{fn_label}_open_retry"
    ok_open = f"{fn_label}_open_ok"
    asm.label(open_retry)
    asm.mov(0, 14)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", ok_open)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", open_retry)
    emit_exit(asm, EXIT_IO_READ)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd_in

    # fstat64(fd_in, &st_in) with EINTR retry
    fstat_retry = f"{fn_label}_fstat_retry"
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.label(fstat_retry)
    asm.mov(0, 11)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", ok_fstat)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", fstat_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_READ)
    asm.label(ok_fstat)

    # Save (st_dev, st_ino) for authoritative post-open fstat64 check in _write_file
    asm.ldr_w(12, SP, 16 + STAT_OFF_DEV)
    asm.str(12, 15, 0)
    asm.ldr(12, SP, 16 + STAT_OFF_INO)
    asm.str(12, 15, 8)

    # Early static alias fast-fail (handles read-only aliased inputs before compute);
    # authoritative TOCTOU-free check runs on the opened output fd in _write_file.
    asm.mov(0, 9)
    asm.add_imm(1, SP, 176)
    asm.movz(16, SYS_STAT64)
    asm.svc(0x80)
    no_alias = f"{fn_label}_no_alias"
    asm.b_cond("cs", no_alias)

    asm.ldr_w(12, SP, 16 + STAT_OFF_DEV)
    asm.ldr_w(13, SP, 176 + STAT_OFF_DEV)
    asm.cmp(12, 13)
    asm.b_cond("ne", no_alias)
    asm.ldr(12, SP, 16 + STAT_OFF_INO)
    asm.ldr(13, SP, 176 + STAT_OFF_INO)
    asm.cmp(12, 13)
    asm.b_cond("ne", no_alias)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_ALIAS_ERR)

    asm.label(no_alias)
    # Load st_size (int64 at +96) and verify min_size <= file_size <= MAX_INPUT_BYTES
    asm.ldr(12, SP, 16 + STAT_OFF_SIZE)  # x12 = file_size
    asm.cmp(12, 10)
    size_lo_ok = f"{fn_label}_size_lo_ok"
    asm.b_cond("hs", size_lo_ok)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_READ)

    asm.label(size_lo_ok)
    asm.mov_imm64(13, MAX_INPUT_BYTES)
    asm.cmp(12, 13)
    size_hi_ok = f"{fn_label}_size_hi_ok"
    asm.b_cond("ls", size_hi_ok)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_READ)

    asm.label(size_hi_ok)
    # Allocate private MAP_ANON buffer of size (file_size + 64) for safe 16B tail vector reads
    asm.add_imm(13, 12, 64)
    emit_mmap_anon(asm, 13, 13, EXIT_MMAP_FAIL)  # x13 = buf_ptr

    # Read exact `file_size` bytes into private buffer (EINTR + partial-read safe)
    asm.mov(9, 13)   # cur_ptr
    asm.mov(10, 12)  # rem
    rd_loop = f"{fn_label}_rd_loop"
    rd_ok = f"{fn_label}_rd_ok"
    rd_nz = f"{fn_label}_rd_nz"
    rd_done = f"{fn_label}_rd_done"
    asm.label(rd_loop)
    asm.cbz(10, rd_done)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", rd_ok)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", rd_loop)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_READ)
    asm.label(rd_ok)
    asm.cbnz(0, rd_nz)
    # Unexpected EOF (file shrank mid-read): fail closed!
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_READ)
    asm.label(rd_nz)
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(rd_loop)

    asm.label(rd_done)
    # Close fd_in (retry on EINTR; fail closed with EXIT_IO_READ on any other error!)
    cl_retry = f"{fn_label}_cl_retry"
    cl_ok = f"{fn_label}_cl_ok"
    asm.label(cl_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.b_cond("cc", cl_ok)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", cl_retry)
    emit_exit(asm, EXIT_IO_READ)
    asm.label(cl_ok)

    asm.mov(0, 13)  # x0 = private buf_ptr
    asm.mov(1, 12)  # x1 = file_size
    asm.add_imm(SP, SP, 352)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """Open output WITHOUT O_TRUNC, fstat64 fd_out (fail closed), verify != (in_dev, in_ino),
    ftruncate(fd_out, 0), write full buffer in EINTR/partial-write loop, and check close(fd_out).

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len, x3 = in_dev, x4 = in_ino
    Preserves x19-x28, FP, LR.
    Exits:
      5 (EXIT_IO_WRITE)  = open / fstat64 / ftruncate / write / close failure
      7 (EXIT_ALIAS_ERR) = aliasing detected on opened fd_out (closed untouched, NO truncation!)
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 160)  # [SP, #16..159] = st_out

    asm.mov(14, 0)  # out_path_ptr
    asm.mov(9, 1)   # cur_ptr
    asm.mov(10, 2)  # rem
    asm.mov(12, 3)  # in_dev
    asm.mov(13, 4)  # in_ino

    # open(out_path, O_WRONLY | O_CREAT, 0644) — NO O_TRUNC! Retry on EINTR.
    open_retry = f"{fn_label}_open_retry"
    ok_open = f"{fn_label}_open_ok"
    asm.label(open_retry)
    asm.mov(0, 14)
    asm.movz(1, O_WRONLY_CREAT)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", ok_open)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", open_retry)
    emit_exit(asm, EXIT_IO_WRITE)
    asm.label(ok_open)
    asm.mov(11, 0)  # fd_out

    # fstat64(fd_out, &st_out) — FAIL CLOSED on error (never truncate!)
    fstat_retry = f"{fn_label}_fstat_retry"
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.label(fstat_retry)
    asm.mov(0, 11)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", ok_fstat)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", fstat_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_WRITE)
    asm.label(ok_fstat)

    # Compare (st_out.st_dev, st_out.st_ino) against (in_dev, in_ino) BEFORE ftruncate!
    no_alias = f"{fn_label}_no_alias"
    asm.ldr_w(14, SP, 16 + STAT_OFF_DEV)
    asm.cmp(14, 12)
    asm.b_cond("ne", no_alias)
    asm.ldr(15, SP, 16 + STAT_OFF_INO)
    asm.cmp(15, 13)
    asm.b_cond("ne", no_alias)
    # TOCTOU-free alias caught! Close fd_out untouched and exit 7!
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_ALIAS_ERR)

    asm.label(no_alias)
    # Safe to ftruncate(fd_out, 0) on the verified descriptor! Retry on EINTR.
    ftrunc_retry = f"{fn_label}_ftrunc_retry"
    ok_ftrunc = f"{fn_label}_ftrunc_ok"
    asm.label(ftrunc_retry)
    asm.mov(0, 11)
    asm.movz(1, 0)
    asm.movz(16, SYS_FTRUNCATE)
    asm.svc(0x80)
    asm.b_cond("cc", ok_ftrunc)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", ftrunc_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_WRITE)
    asm.label(ok_ftrunc)

    # Partial-write + EINTR-safe write loop
    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    ok_w = f"{fn_label}_w_ok"
    w_nz = f"{fn_label}_w_nz"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b_cond("cc", ok_w)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", loop_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_WRITE)
    asm.label(ok_w)
    asm.cbnz(0, w_nz)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, EXIT_IO_WRITE)
    asm.label(w_nz)
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    # Checked close(fd_out) with EINTR retry — fails closed with EXIT_IO_WRITE on error!
    asm.label(done_lbl)
    cl_retry = f"{fn_label}_cl_retry"
    cl_ok = f"{fn_label}_cl_ok"
    asm.label(cl_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.b_cond("cc", cl_ok)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", cl_retry)
    emit_exit(asm, EXIT_IO_WRITE)
    asm.label(cl_ok)

    asm.add_imm(SP, SP, 160)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
