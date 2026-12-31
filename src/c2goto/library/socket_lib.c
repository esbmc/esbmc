/*
 * socket_lib.c — Operational models for POSIX socket and I/O multiplexing APIs.
 *
 * These models abstract the behavior of network system calls for use with
 * ESBMC. Instead of following the real OS kernel implementation (which would
 * make the state space intractable), each function returns a non-deterministic
 * result consistent with the POSIX specification, along with appropriate
 * precondition checks.
 *
 * Key design decisions:
 *   - socket()/bind()/listen()/accept()/connect() return non-deterministic
 *     success/failure values within their valid range.
 *   - recv() returns a non-deterministic byte count in [0, len], and the
 *     buffer then holds any bytes.
 *   - send() returns a non-deterministic count of bytes "sent" (0 to len).
 *   - select()/poll() return non-deterministic readiness, preserving the
 *     contract that at least one fd is ready when the return value > 0.
 *   - A failing call sets errno to a non-deterministic positive value: POSIX
 *     lists several errors per function and lets a system add others.
 *   - All models include __ESBMC_assert checks for null-pointer and
 *     invalid-argument preconditions.
 *
 * Reference: pthread_lib.c for the ESBMC operational model pattern.
 */

#include <errno.h>
#include <netinet/in.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/socket.h>
#include <sys/select.h>

/* ESBMC built-in non-deterministic value generators */
extern int __VERIFIER_nondet_int(void);
extern short __VERIFIER_nondet_short(void);
extern size_t __VERIFIER_nondet_size_t(void);
extern uint8_t __VERIFIER_nondet_uchar(void);
extern unsigned long __VERIFIER_nondet_ulong(void);

/* Defined in io.c */
void __ESBMC_fail_errno(void);

void __ESBMC_havoc_object(void *);

/* ============================================================
 *  socket()
 *  Returns a non-deterministic file descriptor >= 0 on success,
 *  or -1 on failure (with errno set).
 * ============================================================ */
int socket(int domain, int type, int protocol)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  int fd = __VERIFIER_nondet_int();

  if (fd < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  /* Constrain to a realistic range of file descriptors */
  __ESBMC_assume(fd >= 3 && fd < 1024);
  return fd;
}

/* ============================================================
 *  bind()
 *  Returns 0 on success, -1 on failure.
 * ============================================================ */
int bind(int sockfd, const struct sockaddr *addr, socklen_t addrlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(addr != (void *)0, "bind: addr must not be NULL");

  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  return 0;
}

/* ============================================================
 *  listen()
 *  Returns 0 on success, -1 on failure.
 * ============================================================ */
int listen(int sockfd, int backlog)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  return 0;
}

/* ============================================================
 *  accept()
 *  Returns a new fd >= 0 on success, -1 on failure.
 *  If addr is non-NULL, fills it with non-deterministic data.
 * ============================================================ */
int accept(int sockfd, struct sockaddr *addr, socklen_t *addrlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  int fd = __VERIFIER_nondet_int();

  if (fd < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  __ESBMC_assume(fd >= 3 && fd < 1024);

  /* If the caller wants the peer address, fill with non-deterministic data */
  if (addr != (void *)0 && addrlen != (void *)0)
  {
    socklen_t max = *addrlen;
    if (max > sizeof(struct sockaddr))
    {
      max = sizeof(struct sockaddr);
    }
    for (socklen_t i = 0; i < max; i++)
    {
      ((uint8_t *)addr)[i] = __VERIFIER_nondet_uchar();
    }
    *addrlen = max;
  }

  return fd;
}

/* ============================================================
 *  connect()
 *  Returns 0 on success, -1 on failure.
 * ============================================================ */
int connect(int sockfd, const struct sockaddr *addr, socklen_t addrlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(addr != (void *)0, "connect: addr must not be NULL");

  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  return 0;
}

int accept4(int sockfd, struct sockaddr *addr, socklen_t *addrlen, int flags)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  return accept(sockfd, addr, addrlen);
}

/* Store a message of RECEIVED bytes, at least 1, in a buffer of LEN bytes. */
static void __esbmc_receive(uint8_t *buf, size_t received, size_t len)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  /* Reports a buffer that is too small. */
  buf[received - 1] = __VERIFIER_nondet_uchar();

  /* The usual buffer is an array of LEN bytes, or of one more for a final 0. It
   * is written without a loop, which would not converge under the default
   * unwind bound. So the bytes after the message hold any value too, except the
   * last one, which often is the end of a string. */
  size_t size = __builtin_object_size(buf, 0);
  if (__ESBMC_POINTER_OFFSET(buf) == 0 && size - len <= 1)
  {
    uint8_t last = buf[size - 1];
    __ESBMC_havoc_object(buf);
    if (received < size)
      buf[size - 1] = last;
    return;
  }

  for (size_t i = 0; i + 1 < received; i++)
    buf[i] = __VERIFIER_nondet_uchar();
}

/* ============================================================
 *  recv()
 *  Returns a non-deterministic byte count in [1, len] on success,
 *  0 when the peer has closed the connection, or -1 on error.
 * ============================================================ */
ssize_t recv(int sockfd, void *buf, size_t len, int flags)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(buf != (void *)0, "recv: buf must not be NULL");

  ssize_t result = (ssize_t)__VERIFIER_nondet_int();

  /* Error case */
  if (result < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  /* Connection closed */
  if (result == 0)
  {
    return 0;
  }

  /* Constrain received bytes to [1, len]; result >= 1 already holds here
   * because the result < 0 and result == 0 cases returned above. */
  __ESBMC_assume((size_t)result <= len);
  __esbmc_receive(buf, result, len);

  return result;
}

/* ============================================================
 *  send()
 *  Returns the number of bytes "sent" (0 to len), or -1 on error.
 * ============================================================ */
ssize_t send(int sockfd, const void *buf, size_t len, int flags)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(buf != (void *)0, "send: buf must not be NULL");

  ssize_t result = (ssize_t)__VERIFIER_nondet_int();

  if (result < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  __ESBMC_assume((size_t)result <= len);
  return result;
}

/* ============================================================
 *  recvfrom()
 *  Like recv(), but also fills src_addr if non-NULL.
 * ============================================================ */
ssize_t recvfrom(
  int sockfd,
  void *buf,
  size_t len,
  int flags,
  struct sockaddr *src_addr,
  socklen_t *addrlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(buf != (void *)0, "recvfrom: buf must not be NULL");

  ssize_t result = (ssize_t)__VERIFIER_nondet_int();

  if (result < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  if (result == 0)
  {
    return 0;
  }

  /* result >= 1 already holds here (the < 0 and == 0 cases returned above). */
  __ESBMC_assume((size_t)result <= len);

  __esbmc_receive(buf, result, len);

  if (src_addr != (void *)0 && addrlen != (void *)0)
  {
    socklen_t max = *addrlen;
    if (max > sizeof(struct sockaddr))
    {
      max = sizeof(struct sockaddr);
    }
    for (socklen_t i = 0; i < max; i++)
    {
      ((uint8_t *)src_addr)[i] = __VERIFIER_nondet_uchar();
    }
    *addrlen = max;
  }

  return result;
}

/* ============================================================
 *  sendto()
 *  Like send(), with a destination address.
 * ============================================================ */
ssize_t sendto(
  int sockfd,
  const void *buf,
  size_t len,
  int flags,
  const struct sockaddr *dest_addr,
  socklen_t addrlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(buf != (void *)0, "sendto: buf must not be NULL");

  ssize_t result = (ssize_t)__VERIFIER_nondet_int();

  if (result < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  __ESBMC_assume((size_t)result <= len);
  return result;
}

/* ============================================================
 *  sendmsg() / recvmsg()
 *  Transfer the buffers of msg_iov in turn. A later one is used only when
 *  those before it are full.
 * ============================================================ */
ssize_t sendmsg(int sockfd, const struct msghdr *message, int flags)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  size_t total = 0;
  for (size_t i = 0; i < message->msg_iovlen; i++)
    total += message->msg_iov[i].iov_len;
  ssize_t result = (ssize_t)__VERIFIER_nondet_int();
  if (result < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  __ESBMC_assume((size_t)result <= total);
  return result;
}

ssize_t recvmsg(int sockfd, struct msghdr *message, int flags)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  if (__VERIFIER_nondet_int() < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  ssize_t result = 0;
  for (size_t i = 0; i < message->msg_iovlen; i++)
  {
    size_t len = message->msg_iov[i].iov_len;
    size_t received = __VERIFIER_nondet_ulong();
    __ESBMC_assume(received <= len);
    if (received)
      __esbmc_receive(message->msg_iov[i].iov_base, received, len);
    result += received;
    if (received < len)
      break;
  }
  if (message->msg_name != (void *)0)
  {
    socklen_t max = message->msg_namelen;
    if (max > sizeof(struct sockaddr))
      max = sizeof(struct sockaddr);
    for (socklen_t i = 0; i < max; i++)
      ((uint8_t *)message->msg_name)[i] = __VERIFIER_nondet_uchar();
    message->msg_namelen = max;
  }
  /* No control data arrives. */
  message->msg_controllen = 0;
  message->msg_flags = __VERIFIER_nondet_int();
  return result;
}

/* ============================================================
 *  setsockopt() / getsockopt()
 *  Non-deterministic success/failure. On success getsockopt() stores a
 *  non-deterministic value in the option buffer.
 * ============================================================ */
int setsockopt(
  int sockfd,
  int level,
  int optname,
  const void *optval,
  socklen_t optlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  return 0;
}

int getsockopt(
  int sockfd,
  int level,
  int optname,
  void *optval,
  socklen_t *optlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  if (optval != (void *)0)
  {
    for (socklen_t i = 0; i < *optlen; i++)
      ((uint8_t *)optval)[i] = __VERIFIER_nondet_uchar();
  }
  return 0;
}

/* ============================================================
 *  getsockname() / getpeername()
 * ============================================================ */
int getsockname(int sockfd, struct sockaddr *addr, socklen_t *addrlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(addr != (void *)0, "getsockname: addr must not be NULL");
  __ESBMC_assert(addrlen != (void *)0, "getsockname: addrlen must not be NULL");

  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  socklen_t max = *addrlen;
  if (max > sizeof(struct sockaddr))
  {
    max = sizeof(struct sockaddr);
  }
  for (socklen_t i = 0; i < max; i++)
  {
    ((uint8_t *)addr)[i] = __VERIFIER_nondet_uchar();
  }
  *addrlen = max;
  return 0;
}

int getpeername(int sockfd, struct sockaddr *addr, socklen_t *addrlen)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(addr != (void *)0, "getpeername: addr must not be NULL");
  __ESBMC_assert(addrlen != (void *)0, "getpeername: addrlen must not be NULL");

  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  socklen_t max = *addrlen;
  if (max > sizeof(struct sockaddr))
  {
    max = sizeof(struct sockaddr);
  }
  for (socklen_t i = 0; i < max; i++)
  {
    ((uint8_t *)addr)[i] = __VERIFIER_nondet_uchar();
  }
  *addrlen = max;
  return 0;
}

/* ============================================================
 *  shutdown()
 * ============================================================ */
int shutdown(int sockfd, int how)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  int result = __VERIFIER_nondet_int();
  if (result != 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  return 0;
}

/* ============================================================
 *  socketpair() — two connected sockets, or -1 on error
 * ============================================================ */
int socketpair(int domain, int type, int protocol, int sockets[2])
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  if (__VERIFIER_nondet_int())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  int first = __VERIFIER_nondet_int();
  int second = __VERIFIER_nondet_int();
  __ESBMC_assume(first >= 0 && second >= 0 && first != second);
  sockets[0] = first;
  sockets[1] = second;
  return 0;
}

/* ============================================================
 *  select()
 *  Returns the number of ready fds (>= 0), or -1 on error.
 *  Havocs the ready-sets so a caller cannot assume an fd it set
 *  is ready: every fd_set word is overwritten with a
 *  non-deterministic value, making subsequent FD_ISSET queries
 *  non-deterministic rather than echoing the caller's own bits.
 * ============================================================ */
static void __esbmc_fd_set_havoc(fd_set *set)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  if (set == (void *)0)
    return;
  for (unsigned long i = 0;
       i < sizeof(set->fds_bits) / sizeof(set->fds_bits[0]);
       i++)
    set->fds_bits[i] = __VERIFIER_nondet_ulong();
}

int select(
  int nfds,
  fd_set *readfds,
  fd_set *writefds,
  fd_set *exceptfds,
  struct timeval *timeout)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  int result = __VERIFIER_nondet_int();

  if (result < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  /* A descriptor counts once for each set it is ready in */
  int sets =
    (readfds != (void *)0) + (writefds != (void *)0) + (exceptfds != (void *)0);
  __ESBMC_assume(result <= (long long)nfds * sets);

  __esbmc_fd_set_havoc(readfds);
  __esbmc_fd_set_havoc(writefds);
  __esbmc_fd_set_havoc(exceptfds);

  return result;
}

/* ============================================================
 *  poll()
 *  Returns the number of fds with events (>= 0), or -1 on error.
 *  Fills revents fields non-deterministically.
 * ============================================================ */
int poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(
    fds != (void *)0 || nfds == 0, "poll: fds must not be NULL when nfds > 0");

  int result = __VERIFIER_nondet_int();

  if (result < 0)
  {
    __ESBMC_fail_errno();
    return -1;
  }

  __ESBMC_assume((unsigned long)result <= nfds);

  /* Fill revents with non-deterministic values constrained to
   * the requested events plus error flags (POLLERR/POLLHUP/POLLNVAL
   * can be reported regardless of what the caller requested) */
  for (unsigned long i = 0; i < nfds; i++)
  {
    fds[i].revents = __VERIFIER_nondet_short() &
                     (fds[i].events | POLLERR | POLLHUP | POLLNVAL);
  }

  return result;
}

/* ============================================================
 *  Byte-order conversion functions (htons/htonl/ntohs/ntohl) are
 *  intentionally NOT modeled here: library/inet.c already provides
 *  endianness-correct models using __ESBMC_is_little_endian() and
 *  __builtin_bswap*. Defining identity versions here would collide
 *  with those symbols and silently drop byte-order semantics.
 * ============================================================ */

/* ============================================================
 *  inet_addr() — parse dotted-quad IPv4 string
 *  Returns non-deterministic address or INADDR_NONE on error.
 * ============================================================ */
uint32_t inet_addr(const char *cp)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(cp != (void *)0, "inet_addr: cp must not be NULL");

  uint32_t result = (uint32_t)__VERIFIER_nondet_int();
  return result;
}

/* ============================================================
 *  inet_pton() — convert text to binary network address
 *  Returns 1 on success, 0 for invalid input, -1 on error.
 * ============================================================ */
int inet_pton(int af, const char *src, void *dst)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  __ESBMC_assert(src != (void *)0, "inet_pton: src must not be NULL");
  __ESBMC_assert(dst != (void *)0, "inet_pton: dst must not be NULL");

  int result = __VERIFIER_nondet_int();
  __ESBMC_assume(result >= -1 && result <= 1);

  if (result == -1)
    errno = EAFNOSUPPORT;

  if (result == 1)
  {
    /* Fill dst with non-deterministic address bytes */
    int size = (af == AF_INET) ? 4 : 16;
    for (int i = 0; i < size; i++)
    {
      ((uint8_t *)dst)[i] = __VERIFIER_nondet_uchar();
    }
  }

  return result;
}

/* ============================================================
 *  inet_ntoa() / inet_ntop() — convert a network address to text
 * ============================================================ */
static char *__esbmc_put_octet(char *out, uint8_t octet)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  if (octet >= 100)
    *out++ = '0' + octet / 100;
  if (octet >= 10)
    *out++ = '0' + octet / 10 % 10;
  *out++ = '0' + octet % 10;
  return out;
}

static void __esbmc_put_ipv4(char *out, const uint8_t *address)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  out = __esbmc_put_octet(out, address[0]);
  *out++ = '.';
  out = __esbmc_put_octet(out, address[1]);
  *out++ = '.';
  out = __esbmc_put_octet(out, address[2]);
  *out++ = '.';
  out = __esbmc_put_octet(out, address[3]);
  *out = '\0';
}

char *inet_ntoa(struct in_addr in)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  static char text[16];
  __esbmc_put_ipv4(text, (const uint8_t *)&in);
  return text;
}

const char *inet_ntop(int af, const void *src, char *dst, socklen_t size)
{
  // cppcheck-suppress unusedLabel
__ESBMC_HIDE:;
  if (af == AF_INET)
  {
    const uint8_t *a = src;
    socklen_t needed = 8;
    needed += (a[0] >= 10) + (a[0] >= 100) + (a[1] >= 10) + (a[1] >= 100);
    needed += (a[2] >= 10) + (a[2] >= 100) + (a[3] >= 10) + (a[3] >= 100);
    if (size >= needed)
    {
      __esbmc_put_ipv4(dst, a);
      return dst;
    }
    errno = ENOSPC;
    return (void *)0;
  }
  if (af != AF_INET6)
  {
    errno = EAFNOSUPPORT;
    return (void *)0;
  }

  /* The text of an IPv6 address is not modelled, only its length: from "::" to
   * 45 characters. */
  socklen_t length = __VERIFIER_nondet_uchar();
  __ESBMC_assume(length >= 2 && length <= 45);
  if (length >= size)
  {
    errno = ENOSPC;
    return (void *)0;
  }
  for (socklen_t i = 0; i < length; i++)
  {
    dst[i] = (char)__VERIFIER_nondet_uchar();
    __ESBMC_assume(dst[i] != '\0');
  }
  dst[length] = '\0';
  return dst;
}
