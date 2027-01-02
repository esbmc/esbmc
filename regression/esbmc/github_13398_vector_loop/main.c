#include <assert.h>
int nondet_int(void);
typedef int vi __attribute__((vector_size(16)));
int main(void)
{
  int x = nondet_int() & 15;
  vi v = {x + 1, x | 2, 3, 0};
  int c = 0;
  for (; v[3] < 4; v[3]++)
    c++;
  assert(c == 4);
}
