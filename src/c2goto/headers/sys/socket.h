#pragma once

#include <__esbmc/stddefs.h>
#include <stdint.h>
#include <stddef.h>

__ESBMC_C_CPP_BEGIN

/* Guard against the typedef the C library headers expose under their own
 * macro (glibc's __ssize_t_defined, Darwin's _SSIZE_T) so including
 * <sys/types.h> or <unistd.h> alongside this header does not redefine it,
 * and spell it as that libc does: pointer-width on glibc, but long at every
 * data model on Darwin (xnu bsd/i386/_types.h). */
#if !defined(_SSIZE_T_DEFINED) && !defined(__ssize_t_defined) &&               \
  !defined(_SSIZE_T)
#define _SSIZE_T_DEFINED
#define __ssize_t_defined
#define _SSIZE_T
#ifdef __APPLE__
typedef long ssize_t;
#else
typedef __PTRDIFF_TYPE__ ssize_t;
#endif
#endif

/* Address families */
#define AF_UNSPEC    0
#define AF_UNIX      1
#define AF_LOCAL     1
#define AF_INET      2
#define AF_INET6    10

/* Protocol families (aliases for AF_*) */
#define PF_UNSPEC    AF_UNSPEC
#define PF_UNIX      AF_UNIX
#define PF_LOCAL     AF_LOCAL
#define PF_INET      AF_INET
#define PF_INET6     AF_INET6

/* Socket types */
#define SOCK_STREAM    1
#define SOCK_DGRAM     2
#define SOCK_RAW       3
#define SOCK_SEQPACKET 5
#define SOCK_NONBLOCK  0x800
#define SOCK_CLOEXEC   0x80000

/* Longest queue that listen() takes */
#define SOMAXCONN   4096

/* Socket options / levels */
#define SOL_SOCKET     1
#define SO_REUSEADDR   2
#define SO_TYPE        3
#define SO_ERROR       4
#define SO_DONTROUTE   5
#define SO_BROADCAST   6
#define SO_SNDBUF      7
#define SO_RCVBUF      8
#define SO_KEEPALIVE   9
#define SO_OOBINLINE  10
#define SO_LINGER     13
#define SO_REUSEPORT  15
#define SO_RCVLOWAT   18
#define SO_SNDLOWAT   19
#define SO_RCVTIMEO   20
#define SO_SNDTIMEO   21
#define SO_ACCEPTCONN 30

/* Shutdown modes */
#define SHUT_RD    0
#define SHUT_WR    1
#define SHUT_RDWR  2

/* Message flags */
#define MSG_OOB       0x01
#define MSG_PEEK      0x02
#define MSG_DONTROUTE 0x04
#define MSG_CTRUNC    0x08
#define MSG_TRUNC     0x20
#define MSG_DONTWAIT  0x40
#define MSG_EOR       0x80
#define MSG_WAITALL   0x100
#define MSG_NOSIGNAL  0x4000

/* Socket address length type */
typedef unsigned int socklen_t;

/* Generic socket address */
#ifdef __APPLE__
/* The size of an address comes first, and both take one byte. The guard is that
 * of sys/_types/_sa_family_t.h, which <sys/un.h> includes. */
#ifndef _SA_FAMILY_T
#define _SA_FAMILY_T
typedef unsigned char sa_family_t;
#endif
#else
typedef unsigned short sa_family_t;
#endif

struct sockaddr {
#ifdef __APPLE__
    unsigned char  sa_len; // cppcheck-suppress unusedStructMember
#endif
    sa_family_t sa_family; // cppcheck-suppress unusedStructMember
    char        sa_data[14]; // cppcheck-suppress unusedStructMember
};

struct sockaddr_storage {
#ifdef __APPLE__
    unsigned char  ss_len; // cppcheck-suppress unusedStructMember
#endif
    sa_family_t ss_family; // cppcheck-suppress unusedStructMember
    char        __ss_pad1[6]; // cppcheck-suppress unusedStructMember
    int64_t     __ss_align; // cppcheck-suppress unusedStructMember
    char        __ss_pad2[112]; // cppcheck-suppress unusedStructMember
};

/* The guards of glibc and of Apple (sys/_types/_iovec_t.h) */
#if !defined(__iovec_defined) && !defined(_STRUCT_IOVEC)
#define __iovec_defined 1
#define _STRUCT_IOVEC

/* I/O vector for scatter/gather I/O */
struct iovec {
    void  *iov_base; // cppcheck-suppress unusedStructMember
    size_t iov_len; // cppcheck-suppress unusedStructMember
};

#endif /* __iovec_defined */

struct msghdr {
    void         *msg_name; // cppcheck-suppress unusedStructMember
    socklen_t     msg_namelen; // cppcheck-suppress unusedStructMember
    struct iovec *msg_iov; // cppcheck-suppress unusedStructMember
    size_t        msg_iovlen; // cppcheck-suppress unusedStructMember
    void         *msg_control; // cppcheck-suppress unusedStructMember
    size_t        msg_controllen; // cppcheck-suppress unusedStructMember
    int           msg_flags; // cppcheck-suppress unusedStructMember
};

/* The value of SO_LINGER */
struct linger {
    int l_onoff; // cppcheck-suppress unusedStructMember
    int l_linger; // cppcheck-suppress unusedStructMember
};

/* Function declarations */
int    socket(int domain, int type, int protocol);
int    bind(int sockfd, const struct sockaddr *addr, socklen_t addrlen);
int    listen(int sockfd, int backlog);
int    accept(int sockfd, struct sockaddr *addr, socklen_t *addrlen);
int    accept4(int sockfd, struct sockaddr *addr, socklen_t *addrlen,
               int flags);
int    connect(int sockfd, const struct sockaddr *addr, socklen_t addrlen);

ssize_t send(int sockfd, const void *buf, size_t len, int flags);
ssize_t recv(int sockfd, void *buf, size_t len, int flags);
ssize_t sendto(int sockfd, const void *buf, size_t len, int flags,
               const struct sockaddr *dest_addr, socklen_t addrlen);
ssize_t recvfrom(int sockfd, void *buf, size_t len, int flags,
                 struct sockaddr *src_addr, socklen_t *addrlen);

ssize_t sendmsg(int sockfd, const struct msghdr *message, int flags);
ssize_t recvmsg(int sockfd, struct msghdr *message, int flags);

int    setsockopt(int sockfd, int level, int optname,
                  const void *optval, socklen_t optlen);
int    getsockopt(int sockfd, int level, int optname,
                  void *optval, socklen_t *optlen);
int    getsockname(int sockfd, struct sockaddr *addr, socklen_t *addrlen);
int    getpeername(int sockfd, struct sockaddr *addr, socklen_t *addrlen);

int    shutdown(int sockfd, int how);
int    socketpair(int domain, int type, int protocol, int sockets[2]);

__ESBMC_C_CPP_END
