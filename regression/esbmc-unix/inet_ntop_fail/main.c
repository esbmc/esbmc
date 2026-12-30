#include <assert.h>
#include <arpa/inet.h>
#include <sys/socket.h>
int main(void)
{
  struct in_addr a;
  char b[16] = "x";
  // any address
  if (inet_ntop(AF_INET, &a, b, sizeof b))
    assert(b[2] != '.');
}
