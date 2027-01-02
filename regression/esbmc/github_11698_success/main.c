/* GitHub #11698: only the destination is havocked */
#include <assert.h>
#include <stdio.h>
int main(void)
{
  char f[1] = "";
  char d[3] = "ab";
  char other[2] = "cd";
  int k = 5;
  sprintf(d, f);
  assert(other[0] == 'c' && other[1] == 'd');
  assert(k == 5);
}
