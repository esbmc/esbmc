/* #12426: --sv-comp solves the schedules of a program that starts a thread on
 * one shared solver. There too, a pointer offset from an integer equals the
 * pointer to the object at its address. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
unsigned nondet_uint(void);
static void *worker(void *arg)
{
  return arg;
}
int main(void)
{
  pthread_t th;
  pthread_create(&th, 0, worker, 0);
  uint32_t buf[1];
  unsigned off = nondet_uint();
  __ESBMC_assume(off < 4);
  uint32_t *p1 = buf;
  __ESBMC_assume((uintptr_t)p1 != 4);
  uint32_t *p2 = (uint32_t *)(uintptr_t)4 + off;
  if ((intptr_t)p1 == (intptr_t)p2)
    assert(p1 != p2);
  return 0;
}
