#include <pthread.h>
#include <assert.h>

int x=1, m=0; // the init values are ignored

// acquire(l): l=0 /\ l'=1 in one atomic step. Without a body, acquire and
// release would not lock at all.
#define acquire(l)            \
  {                           \
    __ESBMC_atomic_begin();   \
    __ESBMC_assume(l == 0);   \
    l = 1;                    \
    __ESBMC_atomic_end();     \
  }
#define release(l) l = 0

void thr() {
  // No reset of m here, so the lock keeps the threads apart.
  acquire(m); // m=0 /\ m'=1
  x = 0;
  x = 1;
  assert(x>=1);
  release(m);
}

int main() {
  // Two threads, as in 11_spin2003-cex, but the lock is never reset.
  pthread_t t1, t2;
  pthread_create(&t1, NULL, thr, NULL);
  pthread_create(&t2, NULL, thr, NULL);
  return 0;
}
