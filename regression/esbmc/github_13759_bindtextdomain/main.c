#include <assert.h>

char *bindtextdomain(const char *domainname, const char *dirname);

/* --unwind 8 covers comparing "editor" but not copying the directory. */
int main(void)
{
  assert(bindtextdomain("editor", 0)[1] == 'u');

  if (!bindtextdomain("editor", "/opt/editor/share/locale"))
    return 0;
  assert(bindtextdomain("editor", 0)[1] == 'o');
  assert(bindtextdomain("other", 0)[1] == 'u');
}
