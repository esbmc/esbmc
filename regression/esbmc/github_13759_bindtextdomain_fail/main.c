#include <assert.h>

char *bindtextdomain(const char *domainname, const char *dirname);

int main(void)
{
  if (!bindtextdomain("editor", "/opt") || !bindtextdomain("other", "/srv"))
    return 0;
  assert(bindtextdomain("other", 0)[1] != 's');
}
