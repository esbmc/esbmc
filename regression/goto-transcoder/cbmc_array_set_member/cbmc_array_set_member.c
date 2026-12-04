#include <assert.h>

void __CPROVER_array_set(void *, int);

struct S
{
  int head;
  int a[3];
};

int main(void)
{
  struct S s;
  s.head = 9;
  // CBMC fills s byte by byte from s.a to its end, keeping s.head and leaving
  // a[1] == 0x04040404. A nonzero fill through an int pointer is declined
  // rather than translated.
  __CPROVER_array_set(s.a, 4);
  assert(s.a[1] == 4 && s.head == 9);
  return 0;
}
