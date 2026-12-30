#include <assert.h>
#include <sys/socket.h>

int main()
{
  char first[4] = "abc", second[2] = "d";
  struct iovec parts[2] = {{first, sizeof(first)}, {second, sizeof(second)}};
  struct msghdr message = {0};
  message.msg_iov = parts;
  message.msg_iovlen = 2;
  if (recvmsg(3, &message, 0) == 6)
    assert(second[0] == 'd');
}
