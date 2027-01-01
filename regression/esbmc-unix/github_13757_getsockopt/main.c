/* #13757: getsockopt writes only the option buffer, and only on success. */
#include <assert.h>
#include <sys/socket.h>

int main(void)
{
  int values[3] = {1, 2, 3};
  socklen_t length = sizeof values[1];
  if (getsockopt(3, SOL_SOCKET, SO_RCVBUF, &values[1], &length) != 0)
    assert(values[1] == 2);
  assert(values[0] == 1 && values[2] == 3);
  return 0;
}
