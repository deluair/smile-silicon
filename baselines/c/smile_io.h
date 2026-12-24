#ifndef SMILE_IO_H
#define SMILE_IO_H

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_IN_U32  0x4C494D53U /* "SMIL" little-endian */
#define MAGIC_OUT_U32 0x4F494D53U /* "SMIO" little-endian */
#define PROTO_VERSION 1U
#define HEADER_BYTES  64U

#define MODE_SABR_EVAL    0U
#define MODE_SABR_CALIB   1U
#define MODE_HESTON_GRID  2U
#define MODE_HESTON_CALIB 3U
#define MODE_ULP_PROBE    4U

#define MAX_STRIKES     65536ULL
#define MAX_BATCH       65536ULL
#define MAX_ITER_LIMIT  200ULL
#define MAX_INPUT_BYTES  (64ULL * 1024ULL * 1024ULL)
#define MAX_OUTPUT_BYTES (256ULL * 1024ULL * 1024ULL)

#define EXIT_OK            0
#define EXIT_BAD_ARGS      1
#define EXIT_IO_READ       2
#define EXIT_BAD_HEADER    3
#define EXIT_DOMAIN_ERR    4
#define EXIT_IO_WRITE      5
#define EXIT_MMAP_FAIL     6
#define EXIT_ALIAS_ERR     7
#define EXIT_NONFINITE_OUT 8

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t flags;
    uint64_t n_strikes;
    uint64_t n_batch;
    uint64_t max_iter;
    uint64_t reserved0;
    uint64_t reserved1;
    uint64_t reserved2;
} SmileInHeader;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t status;
    uint64_t n_strikes;
    uint64_t n_batch;
    uint64_t elapsed_ticks;
    uint64_t cntfrq_hz;
    uint64_t n_aux0;
    uint64_t n_aux1;
} SmileOutHeader;

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline int check_all_finite(const double *arr, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!is_finite_f64(arr[i])) {
            return 0;
        }
    }
    return 1;
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t freq;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(freq));
    return freq;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

typedef struct {
    uint8_t *buf;
    size_t size;
    uint64_t st_dev;
    uint64_t st_ino;
} PrivateInput;

static inline int read_private_input(const char *in_path, const char *out_path, PrivateInput *out) {
    int fd = -1;
    do {
        fd = open(in_path, O_RDONLY);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return EXIT_IO_READ;

    struct stat st_in;
    int rc;
    do {
        rc = fstat(fd, &st_in);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        close(fd);
        return EXIT_IO_READ;
    }

    out->st_dev = (uint64_t)st_in.st_dev;
    out->st_ino = (uint64_t)st_in.st_ino;

    struct stat st_out;
    if (stat(out_path, &st_out) == 0) {
        if ((uint64_t)st_out.st_dev == out->st_dev && (uint64_t)st_out.st_ino == out->st_ino) {
            close(fd);
            return EXIT_ALIAS_ERR;
        }
    }

    if (st_in.st_size < (off_t)HEADER_BYTES || (uint64_t)st_in.st_size > MAX_INPUT_BYTES) {
        close(fd);
        return EXIT_IO_READ;
    }

    size_t sz = (size_t)st_in.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz + 64U);
    if (!buf) {
        close(fd);
        return EXIT_MMAP_FAIL;
    }
    memset(buf + sz, 0, 64U);

    size_t off = 0;
    while (off < sz) {
        ssize_t n = read(fd, buf + off, sz - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            return EXIT_IO_READ;
        }
        if (n == 0) {
            free(buf);
            close(fd);
            return EXIT_IO_READ;
        }
        off += (size_t)n;
    }

    do {
        rc = close(fd);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        free(buf);
        return EXIT_IO_READ;
    }

    out->buf = buf;
    out->size = sz;
    return EXIT_OK;
}

static inline int write_safe_output(
    const char *out_path, const void *buf, size_t len, uint64_t in_dev, uint64_t in_ino
) {
    int fd = -1;
    /* Open WITHOUT O_TRUNC to prevent TOCTOU input clobbering */
    do {
        fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return EXIT_IO_WRITE;

    struct stat st_out;
    int rc;
    do {
        rc = fstat(fd, &st_out);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        close(fd);
        return EXIT_IO_WRITE;
    }

    if ((uint64_t)st_out.st_dev == in_dev && (uint64_t)st_out.st_ino == in_ino) {
        close(fd);
        return EXIT_ALIAS_ERR;
    }

    do {
        rc = ftruncate(fd, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        close(fd);
        return EXIT_IO_WRITE;
    }

    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return EXIT_IO_WRITE;
        }
        if (n == 0) {
            close(fd);
            return EXIT_IO_WRITE;
        }
        p += (size_t)n;
        rem -= (size_t)n;
    }

    /* Checked close */
    do {
        rc = close(fd);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) return EXIT_IO_WRITE;

    return EXIT_OK;
}

#endif /* SMILE_IO_H */
