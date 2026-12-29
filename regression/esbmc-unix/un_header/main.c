#include <assert.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>

int main(void)
{
  struct sockaddr_un u;
  memset(&u, 0, sizeof u);
  u.sun_family = AF_UNIX;
  // the family is at the same place in every address
  assert(((struct sockaddr *)&u)->sa_family == AF_UNIX);
  assert(((struct sockaddr_in *)&u)->sin_family == AF_UNIX);
  assert(((struct sockaddr_storage *)&u)->ss_family == AF_UNIX);
}
