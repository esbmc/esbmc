#include <assert.h>

union address
{
  int *pointer;
  unsigned long value;
};

int main(void)
{
  int a[8] = {0};
  union address u;
  u.pointer = a;
  for (int i = 0; i < 5; i++)
    u.value += sizeof(int);
  *u.pointer = 1;
  assert(a[5] == 0);
}
