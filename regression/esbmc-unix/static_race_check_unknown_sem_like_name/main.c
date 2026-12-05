#include <pthread.h>
typedef struct { int value; } my_sem_t;
my_sem_t s;
void *thr(void *a) { s.value = 1; return 0; }
int main(void) {
  pthread_t t;
  pthread_create(&t, 0, thr, 0);
  s.value = 2;
  pthread_join(t, 0);
  return 0;
}
