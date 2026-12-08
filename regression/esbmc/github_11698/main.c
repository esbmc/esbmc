#include <assert.h>
#include <stdio.h>
char empty[4];
int main(void)
{
  char f[3] = "xd";
  f[0] = '%';
  char d[8] = "abcdefg";
  int r = sprintf(d, f, 5);
  assert(r == 1 && d[0] == '5' && d[1] == '\0' && d[2] == 'c');
  r = sprintf(d + 2, empty);
  assert(r == 0 && d[2] == '\0' && d[3] == 'd');
}
