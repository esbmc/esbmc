#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <sys/select.h>
#include <sys/socket.h>

int main(void)
{
  char buffer[4];
  struct sockaddr addr;
  socklen_t len = 0;
  int fd = 3;

  if (socket(AF_UNIX, SOCK_DGRAM, 0) < 0)
    assert(errno != EMFILE);
  if (bind(fd, &addr, len) < 0)
    assert(errno != EACCES);
  if (listen(fd, 1) < 0)
    assert(errno != EOPNOTSUPP);
  if (accept(fd, &addr, &len) < 0)
    assert(errno != EINTR);
  if (connect(fd, &addr, len) < 0)
    assert(errno != EINPROGRESS);
  if (recv(fd, buffer, 4, MSG_DONTWAIT) < 0)
    assert(errno != EAGAIN);
  if (send(fd, buffer, 4, 0) < 0)
    assert(errno != ENOBUFS);
  if (recvfrom(fd, buffer, 4, 0, NULL, NULL) < 0)
    assert(errno != ETIMEDOUT);
  if (sendto(fd, buffer, 4, 0, &addr, len) < 0)
    assert(errno != EMSGSIZE);
  if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, buffer, 4) < 0)
    assert(errno != EDOM);
  if (getsockopt(fd, SOL_SOCKET, SO_REUSEADDR, buffer, &len) < 0)
    assert(errno != ENOTSOCK);
  if (getsockname(fd, &addr, &len) < 0)
    assert(errno != ENOMEM);
  if (getpeername(fd, &addr, &len) < 0)
    assert(errno != EBADF);
  if (shutdown(fd, SHUT_RD) < 0)
    assert(errno != EINVAL);
  if (select(1, NULL, NULL, NULL, NULL) < 0)
    assert(errno != EPERM);
  return 0;
}
