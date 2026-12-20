#include <pthread.h>
int r;
void *thr(void *a) { int y = r; return (void *)(long)y; }
int main(void) {
  pthread_t t;
  r = pthread_create(&t, 0, thr, 0);
  pthread_join(t, 0);
  return 0;
}
