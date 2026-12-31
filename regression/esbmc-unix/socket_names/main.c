#include <assert.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <sys/socket.h>
int main(void)
{
  struct sockaddr_in a = {0};
  struct linger l = {1, 5};
  int error = 0, one = 1, r;
  socklen_t n = sizeof error;

  a.sin_family = AF_INET;
  a.sin_port = htons(80);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  assert(ntohs(a.sin_port) == 80);
  r = listen(3, SOMAXCONN);
  r = getsockopt(3, SOL_SOCKET, SO_ERROR, &error, &n);
  r = setsockopt(3, SOL_SOCKET, SO_LINGER, &l, sizeof l);
  r = setsockopt(3, SOL_SOCKET, SO_BROADCAST, &one, sizeof one);
  assert(IN_MULTICAST(0xe0000001) && !IN_MULTICAST(INADDR_LOOPBACK));

  int s[2] = {-1, -1};
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0)
    assert(s[0] >= 0 && s[1] >= 0 && s[0] != s[1]);
  else
    assert(s[0] == -1);
}
