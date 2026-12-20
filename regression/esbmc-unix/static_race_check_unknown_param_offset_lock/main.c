#include <pthread.h>
pthread_mutex_t ms[2] = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER};
int x;
void bump(pthread_mutex_t *p) { pthread_mutex_lock(p + 1); x++; pthread_mutex_unlock(p + 1); }
void *t(void *a) { bump(&ms[0]); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(&ms[0]); x = 2; pthread_mutex_unlock(&ms[0]); pthread_join(a, 0); return 0; }
