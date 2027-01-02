#include <netdb.h>

int main(void)
{
  struct hostent *host = gethostbyname("localhost");
  return *host->h_addr_list[0];
}
