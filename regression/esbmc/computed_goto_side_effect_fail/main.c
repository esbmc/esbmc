#include <assert.h>

int main(void)
{
  static void *labels[] = {&&first, &&second, &&third};
  int i = 1;
  goto *labels[i++];
first:
third:
  return 0;
second:
  assert(i != 2);
  return 0;
}
