#define _GNU_SOURCE
#include <assert.h>
#include <unistd.h>
int main(void)
{
  char a[2] = {1, 2}, b[2] = {0};
  swab(a, b, 2);
  assert(b[0] == 0);
}
