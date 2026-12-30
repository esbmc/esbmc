#pragma once

#include <sys/socket.h>

__ESBMC_C_CPP_BEGIN

/* On macOS, <sys/types.h> defines fd_set and these macros too. Agree with it on
 * the type, and use its guard (sys/_types/_fd_def.h), so that either header can
 * come first. */
#ifdef __APPLE__
typedef int __ESBMC_fd_mask;
#else
typedef unsigned long __ESBMC_fd_mask;
#endif

#undef FD_SETSIZE
#undef FD_ZERO
#undef FD_SET
#undef FD_CLR
#undef FD_ISSET

/* Number of file descriptors that fit in fd_set */
#define FD_SETSIZE 1024
#define __ESBMC_FD_BITS (8 * sizeof(__ESBMC_fd_mask))

#ifndef _FD_SET
#define _FD_SET
typedef struct fd_set {
    __ESBMC_fd_mask fds_bits[FD_SETSIZE / __ESBMC_FD_BITS];
} fd_set;
#endif

#define FD_ZERO(set) \
    do { \
        unsigned int __i; \
        for (__i = 0; __i < sizeof(fd_set) / sizeof(__ESBMC_fd_mask); __i++) \
            ((fd_set *)(set))->fds_bits[__i] = 0; \
    } while (0)

#define FD_SET(fd, set) \
    ((fd_set *)(set))->fds_bits[(fd) / __ESBMC_FD_BITS] \
        |= (1UL << ((fd) % __ESBMC_FD_BITS))

#define FD_CLR(fd, set) \
    ((fd_set *)(set))->fds_bits[(fd) / __ESBMC_FD_BITS] \
        &= ~(1UL << ((fd) % __ESBMC_FD_BITS))

#define FD_ISSET(fd, set) \
    (((fd_set *)(set))->fds_bits[(fd) / __ESBMC_FD_BITS] \
        & (1UL << ((fd) % __ESBMC_FD_BITS)))

/* Guard with the macros both libcs use -- glibc's __timeval_defined
 * (bits/types/struct_timeval.h) and Apple's _STRUCT_TIMEVAL
 * (sys/_types/_timeval.h). Defining theirs makes any SDK header that would
 * define timeval skip it; honouring theirs stops us redefining it when a
 * system header we do not shadow got there first. */
#if !defined(__timeval_defined) && !defined(_STRUCT_TIMEVAL)
#define __timeval_defined 1
#define _STRUCT_TIMEVAL struct timeval
struct timeval {
    long tv_sec; // cppcheck-suppress unusedStructMember
    long tv_usec; // cppcheck-suppress unusedStructMember
};
#endif

/* The system declares poll in another header, so use that one if there is one:
 * a second definition of struct pollfd would clash with it. */
#if __has_include(<sys/poll.h>)
#  include <sys/poll.h>
#else
struct pollfd {
    int   fd; // cppcheck-suppress unusedStructMember
    short events; // cppcheck-suppress unusedStructMember
    short revents; // cppcheck-suppress unusedStructMember
};

#define POLLIN     0x0001
#define POLLPRI    0x0002
#define POLLOUT    0x0004
#define POLLERR    0x0008
#define POLLHUP    0x0010
#define POLLNVAL   0x0020
#define POLLRDNORM 0x0040
#define POLLWRNORM 0x0100

typedef unsigned long nfds_t;

int poll(struct pollfd *fds, nfds_t nfds, int timeout);
#endif

int select(int nfds, fd_set *readfds, fd_set *writefds,
           fd_set *exceptfds, struct timeval *timeout);

__ESBMC_C_CPP_END
