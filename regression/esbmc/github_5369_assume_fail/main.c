/* What one path assumes of an unresolvable location must not hold on the other
 * path once they merge (#5369). */
#include <assert.h>

struct dev
{
  int irq;
  int state;
};
struct dev *nondet_dev(void);
_Bool nondet_bool(void);

int main(void)
{
  struct dev *d = nondet_dev();
  _Bool started = nondet_bool();
  if (started)
    __ESBMC_assume(d->state == 1);
  if (!started)
    assert(d->state == 1);
  return 0;
}
