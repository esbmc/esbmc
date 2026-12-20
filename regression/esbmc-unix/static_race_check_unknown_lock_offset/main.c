#include <pthread.h>
pthread_mutex_t locks[2];
int x;
void *thr(void *a) { pthread_mutex_lock(&locks[0]); x = x + 1; pthread_mutex_unlock(&locks[0]); return 0; }
int main(void) {
  pthread_t t;
  pthread_create(&t, 0, thr, 0);
  pthread_mutex_lock(locks + 1);
  x = x + 1;
  pthread_mutex_unlock(locks + 1);
  pthread_join(t, 0);
  return 0;
}
