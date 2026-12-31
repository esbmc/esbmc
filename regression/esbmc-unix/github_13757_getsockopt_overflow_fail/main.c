/* #13757: getsockopt writes up to *optlen bytes, more than the buffer has. */
#include <sys/socket.h>

int main(void)
{
  int size = 0;
  socklen_t length = 2 * sizeof size;
  getsockopt(3, SOL_SOCKET, SO_RCVBUF, &size, &length);
  return 0;
}
