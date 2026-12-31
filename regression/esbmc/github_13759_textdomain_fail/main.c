#include <assert.h>
#include <string.h>

char *textdomain(const char *domainname);

int main(void)
{
  if (!textdomain("editor"))
    return 0;
  assert(strcmp(textdomain(NULL), "messages") == 0);
}
