#include <assert.h>
#include <sys/socket.h>
int main(void)
{
  int error = 0;
  socklen_t n = sizeof error;
  if (getsockopt(3, SOL_SOCKET, SO_ERROR, &error, &n) == 0)
    assert(error == 0);
}
