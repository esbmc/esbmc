#include <netdb.h>

int main(void)
{
  struct addrinfo *list;
  if (getaddrinfo("localhost", "80", NULL, &list) != 0)
    return 1;
  __ESBMC_assert(list->ai_next == NULL, "one address");
  freeaddrinfo(list);
  return 0;
}
