#include <assert.h>
#include <sys/socket.h>
#include <sys/uio.h>

int main(void)
{
  char a[4];
  struct iovec v = {a, sizeof a};
  assert(v.iov_len == 0);
}
