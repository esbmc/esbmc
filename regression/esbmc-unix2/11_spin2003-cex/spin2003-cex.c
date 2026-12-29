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
  m = 0; // breaks mutual exclusion: it frees a lock another thread holds
  acquire(m); // m=0 /\ m'=1
  x = 0;
  x = 1;
  assert(x>=1);
  release(m);
}

int main() {
  // The counterexample needs two threads in the critical section.
  pthread_t t1, t2;
  pthread_create(&t1, NULL, thr, NULL);
  pthread_create(&t2, NULL, thr, NULL);
  return 0;
}
