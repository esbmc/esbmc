#include <pthread.h>
pthread_mutex_t m[2];
int x;
int __VERIFIER_nondet_int(void);
void *thr(void *a) { pthread_mutex_lock(m); x = x + 1; pthread_mutex_unlock(m); return 0; }
int main(void) {
  int i = __VERIFIER_nondet_int();
  if (i < 0 || i > 1) return 0;
  pthread_t t;
  pthread_create(&t, 0, thr, 0);
  pthread_mutex_lock(m + i);
  x = x + 1;
  pthread_mutex_unlock(m + i);
  pthread_join(t, 0);
  return 0;
}
