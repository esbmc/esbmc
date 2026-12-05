#include <pthread.h>
pthread_mutex_t m1, m2;
int x;
void *pick(void) { return &m2; }
void *thr(void *l) {
  l = pick();
  pthread_mutex_lock(l);
  x = x + 1;
  pthread_mutex_unlock(l);
  return 0;
}
int main(void) {
  pthread_t t;
  pthread_create(&t, 0, thr, &m1);
  pthread_mutex_lock(&m1);
  x = x + 1;
  pthread_mutex_unlock(&m1);
  pthread_join(t, 0);
  return 0;
}
