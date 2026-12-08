#include <pthread.h>
int a, g;
pthread_t t1, t2;
void *producer(void *x) { return &g; }
void *writer(void *x) { g = 1; return 0; }
void use(void *p) {
  pthread_join(t1, &p);
  *(int *)p = 2;
}
int main(void) {
  pthread_create(&t1, 0, producer, 0);
  pthread_create(&t2, 0, writer, 0);
  use(&a);
  return 0;
}
