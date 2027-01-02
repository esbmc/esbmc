#include <assert.h>
#include <stdlib.h>
#include <string.h>
int main(void)
{
  double x = drand48();
  assert(x >= 0.0 && x < 1.0);
  char buf[8];
  char *end = stpcpy(buf, "ab");
  assert(end == buf + 2);
  *end = 'c';
  return 0;
}
