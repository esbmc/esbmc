#include <pthread.h>
struct { pthread_mutex_t m; int n; } s = {PTHREAD_MUTEX_INITIALIZER, 0};
void *t(void *a) { pthread_mutex_lock(&s.m); s.n++; pthread_mutex_unlock(&s.m); return 0; }
int main(void) { pthread_t a; pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(&s.m); s.n = 2; pthread_mutex_unlock(&s.m); pthread_join(a, 0); return 0; }
