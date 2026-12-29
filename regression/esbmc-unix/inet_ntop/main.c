#include <assert.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <errno.h>
#include <string.h>
int main(void)
{
  struct in_addr a;
  char b[46];
  a.s_addr = htonl(0x7f000001);
  assert(strcmp(inet_ntoa(a), "127.0.0.1") == 0);
  assert(inet_ntop(AF_INET, &a, b, 9) == NULL && errno == ENOSPC);
  assert(inet_ntop(AF_INET, &a, b, 10) == b);
  assert(strcmp(b, "127.0.0.1") == 0);
  a.s_addr = htonl(0xffffff0a);
  assert(strcmp(inet_ntoa(a), "255.255.255.10") == 0);

  unsigned char six[16] = {0};
  assert(inet_ntop(AF_INET6, six, b, 2) == NULL);
  if (inet_ntop(AF_INET6, six, b, sizeof b))
    assert(b[0] != 0 && b[1] != 0);
  assert(inet_ntop(-5, &a, b, sizeof b) == NULL && errno == EAFNOSUPPORT);
}
