/* #13757: getsockopt stores the option value on success. */
#include <assert.h>
#include <sys/socket.h>

int main(void)
{
  int size = 0;
  socklen_t length = sizeof size;
  if (getsockopt(3, SOL_SOCKET, SO_RCVBUF, &size, &length) == 0)
    assert(size == 0);
  return 0;
}
