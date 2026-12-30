#include <assert.h>
#include <sys/socket.h>

int main()
{
  char first[4], second[2];
  struct iovec parts[2] = {{first, sizeof(first)}, {second, sizeof(second)}};
  struct msghdr message = {0};
  message.msg_iov = parts;
  message.msg_iovlen = 2;
  ssize_t count = recvmsg(3, &message, 0);
  assert(count >= -1 && count <= 6);
  count = sendmsg(3, &message, 0);
  assert(count >= -1 && count <= 6);
}
