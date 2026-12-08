#include <assert.h>
#include <stdio.h>
#include <string.h>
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
  char g[3];
  memcpy(g, "%d", 3);
  r = sprintf(d, g, 7);
  assert(r == 1 && d[0] == '7');
  char h[4] = "x%d";
  r = sprintf(d, &h[1], 8);
  assert(r == 1 && d[0] == '8');
  unsigned char u[3] = "%d";
  r = sprintf(d, (char *)u, 9);
  assert(r == 1 && d[0] == '9');
}
