/* As ts_pdr_llm_cti, but the model answers i <= 3, which holds when the
 * loop is first reached and is not preserved. PDR must reject it. */
#include <assert.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0, x = 0, y = 0;

  while (i < n)
  {
    if (i % 2 == 0)
      x++;
    else
      y++;
    i++;
  }

  assert(x + y == n);
  return 0;
}
