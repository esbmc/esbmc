#include <assert.h>

union address
{
  int *pointer;
  unsigned long value;
};

// The havoc of the second loop covers a, but the first loop has lost where the
// pointer points, and the guard gives a[5] its value back.
int main(void)
{
  int a[8] = {0};
  union address u;
  u.pointer = a;
  for (int i = 0; i < 5; i++)
    u.value += sizeof(int);
  while (a[5] == 0)
  {
    *u.pointer = 1;
    assert(a[5] == 0);
  }
}
