#include <assert.h>
int main(void)
{
  int s = 0;
  for (int i = 0; i < 4; i++)
    s++;
  assert(s != 4);
  return 0;
}
