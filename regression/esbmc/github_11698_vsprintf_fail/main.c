#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
static void format(char *d, const char *f, ...)
{
  va_list ap;
  va_start(ap, f);
  vsprintf(d, f, ap);
  va_end(ap);
}
int main(void)
{
  char *f = malloc(1);
  if (!f)
    return 0;
  f[0] = '\0';
  char d[3] = "ab";
  format(d, f);
  assert(d[0] != '\0');
}
