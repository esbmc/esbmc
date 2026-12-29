#include <assert.h>
#include <stdlib.h>

char *textdomain(const char *domainname);

int main(void)
{
  char *domain = malloc(8);
  if (!domain)
    return 0;
  domain[0] = 'e';
  domain[1] = '\0';
  char *set = textdomain(domain);
  free(domain);
  if (set)
    assert(textdomain(NULL)[0] == 'm');
}
