#include <stddef.h>

struct iter
{
  unsigned char *data;
  size_t len;
  size_t start;
  size_t end;
  size_t effects;
};

unsigned char buf[2];

int main(void)
{
  struct iter it = {buf, 2, 0, 2, 0};
  size_t n;
  __CPROVER_assume(n <= 2);
  for (size_t i = 0; i < n; ++i)
    __CPROVER_assigns(i, it)
    __CPROVER_loop_invariant(
      i <= n && it.data == buf && it.len == 2 && it.start <= it.end &&
      it.end <= it.len)
    {
      ++it.effects;
    }
  if (it.start < it.end)
    return it.data[it.start];
  return 0;
}
