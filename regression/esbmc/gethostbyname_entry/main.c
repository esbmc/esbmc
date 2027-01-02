#include <netdb.h>
#include <netinet/in.h>
#include <string.h>

int main(void)
{
  struct sockaddr_in to;
  struct hostent *host = gethostbyname("localhost");
  if (!host || host->h_length != sizeof(to.sin_addr))
    return 1;
  memcpy(&to.sin_addr, host->h_addr_list[0], sizeof(to.sin_addr));

  struct servent *service = getservbyname("http", "tcp");
  if (!service)
    return 1;
  __ESBMC_assert(strcmp(service->s_name, "http") == 0, "the name asked for");
  __ESBMC_assert(service->s_port >= 0, "a port");

  struct protoent *protocol = getprotobyname("tcp");
  return protocol ? protocol->p_proto : 1;
}
