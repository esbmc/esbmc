// Issue #11263: under --partial-order the cut path keeps its guard; it must
// not hide the unwinding assertion inside an atomic section.
#include <pthread.h>
int x;
int nondet_int(void);
void *t(void *a) { x = 1; return 0; }
int main(void)
{
  pthread_t id;
  int n = nondet_int();
  __ESBMC_atomic_begin();
  pthread_create(&id, 0, t, 0);
  for (int i = 0; i < n; i++)
    __ESBMC_assert(i < 4, "at most four iterations");
  __ESBMC_atomic_end();
  return 0;
}
