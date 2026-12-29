#include <assert.h>
#include <string.h>

char *textdomain(const char *domainname);

struct
{
  char domain[8];
  int version;
} package = {"editor", 1};

int main(void)
{
  assert(strcmp(textdomain(NULL), "messages") == 0);

  if (!textdomain(package.domain))
    return 0;
  assert(strcmp(textdomain(NULL), "editor") == 0);
}
