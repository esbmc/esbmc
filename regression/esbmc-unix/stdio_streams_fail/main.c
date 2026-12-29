#include <assert.h>
#include <stdio.h>
int main(void)
{
  fpos_t p, q;
  if (fgetpos(stdin, &p) || fgetpos(stdin, &q))
    return 0;
  // the position is not known
  unsigned char *a = (unsigned char *)&p;
  a[0] = 1;
  if (fgetpos(stdin, &p) == 0)
    assert(a[0] == 1);
}
