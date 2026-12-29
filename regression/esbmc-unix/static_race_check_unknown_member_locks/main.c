#include <pthread.h>
struct { pthread_mutex_t m1, m2; } s = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER};
int x;
void *t(void *a) { pthread_mutex_lock(&s.m1); x++; pthread_mutex_unlock(&s.m1); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(&s.m2); x = 2; pthread_mutex_unlock(&s.m2); pthread_join(a, 0); return 0; }
