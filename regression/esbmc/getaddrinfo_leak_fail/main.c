#include <netdb.h>

int main(void)
{
  struct addrinfo *list;
  return getaddrinfo("localhost", "80", NULL, &list) != 0;
}
