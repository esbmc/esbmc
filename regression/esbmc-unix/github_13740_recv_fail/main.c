#include <assert.h>
#include <errno.h>
#include <sys/socket.h>

int main(void)
{
  char buffer[4];
  int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
  if (fd < 0)
    return 0;
  if (recv(fd, buffer, 4, MSG_DONTWAIT) < 0)
    assert(errno != EAGAIN);
  return 0;
}
