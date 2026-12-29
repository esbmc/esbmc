#include <assert.h>
#include <sys/uio.h>
#include <netinet/in.h>

int main(void)
{
  char a[4];
  struct iovec v = {a, sizeof a};
  struct msghdr m = {0};
  m.msg_iov = &v;
  assert(m.msg_iov->iov_len == 4);
}
