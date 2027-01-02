#include <netdb.h>
#include <netinet/in.h>
#include <string.h>
#include <sys/socket.h>

int main(void)
{
  struct addrinfo hints, *list;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo("localhost", "80", &hints, &list) != 0)
    return 1;
  int port = 0;
  for (struct addrinfo *a = list; a; a = a->ai_next)
  {
    __ESBMC_assert(a->ai_family == AF_INET, "the family asked for");
    port = ((struct sockaddr_in *)a->ai_addr)->sin_port;
  }
  freeaddrinfo(list);
  return port != 0;
}
