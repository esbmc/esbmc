#include <pthread.h>
#include <stdint.h>
int g;
void set(intptr_t n) { *(int *)n = 1; }
void never(void) { set(0); }
void *thr(void *a) { set((intptr_t)&g); return 0; }
int main(void) {
  pthread_t t;
  pthread_create(&t, 0, thr, 0);
  g = 2;
  pthread_join(t, 0);
  return 0;
}
