/* GitHub #12005: the bound a function with no body writes is unknown, so the
 * loop may run and reach the assertion. */
#include <assert.h>

void get(unsigned *n);

int main(void)
{
  unsigned n = 0;
  get(&n);
  for (unsigned i = 0; i < n; i++)
    assert(0);
  return 0;
}
