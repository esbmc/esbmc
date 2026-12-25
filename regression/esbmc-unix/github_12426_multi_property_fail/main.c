/* #12426: --multi-property converts each claim on the solver symex already used,
 * which must not lose on which path q is offset from an integer. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
static void *worker(void *arg)
{
  return arg;
}
_Bool nondet_bool(void);
unsigned nondet_uint(void);
char *nondet_ptr(void);
char a[2];
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  unsigned off = nondet_uint();
  __ESBMC_assume(off < 4);
  _Bool c = nondet_bool();
  char *n = nondet_ptr();
  char *base = (char *)(uintptr_t)4;
  char *q = c ? base + off : n;
  char *p = &a[0];
  __ESBMC_assume(!c);
  __ESBMC_assume(__ESBMC_POINTER_OBJECT(base) == 1);
  __ESBMC_assume(__ESBMC_POINTER_OBJECT(q) == 1);
  __ESBMC_assume((uintptr_t)q == (uintptr_t)p);
  __ESBMC_assume(q != p);
  assert(off == 7);
  return 0;
}
