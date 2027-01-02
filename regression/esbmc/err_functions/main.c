#include <assert.h>
#include <stdlib.h>

void errx(int status, const char *format, ...);
void warn(const char *format, ...);
void error(int status, int errnum, const char *format, ...);

int main(void)
{
  int *p = malloc(sizeof(int));
  if (!p)
    errx(1, "malloc");
  *p = 1;
  warn("%d", *p);
  error(0, 0, "%d", *p);
  free(p);
  error(2, 0, "stop");
  assert(0);
}
