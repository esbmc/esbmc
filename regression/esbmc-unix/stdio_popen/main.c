#include <assert.h>
#include <stdio.h>
int main(void)
{
  assert(TMP_MAX >= 25);
  FILE *f = popen("ls", "r");
  if (!f)
    return 0;
  assert(f != stdin && f != stdout);
  flockfile(f);
  int c = getc_unlocked(f);
  c = putc_unlocked('a', stdout);
  assert(c == 'a' || c == EOF);
  funlockfile(f);
  c = pclose(f);
}
