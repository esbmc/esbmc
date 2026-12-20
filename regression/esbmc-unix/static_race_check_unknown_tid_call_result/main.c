#include <pthread.h>
int x;
pthread_t id_of(pthread_t v) { return v; }
void *f1(void *a) { x = 1; return 0; }
void *f2(void *a) { return 0; }
int main(void) {
  pthread_t t1, t2;
  pthread_create(&t1, 0, f1, 0);
  pthread_create(&t2, 0, f2, 0);
  t1 = id_of(t2);
  pthread_join(t1, 0);
  x = 2;
  return 0;
}
