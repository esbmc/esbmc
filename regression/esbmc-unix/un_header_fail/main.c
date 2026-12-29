#include <assert.h>
#include <sys/un.h>
#include <sys/socket.h>

int main(void)
{
  struct sockaddr_un u;
  u.sun_family = AF_UNIX;
  assert(((struct sockaddr *)&u)->sa_family == AF_INET);
}
