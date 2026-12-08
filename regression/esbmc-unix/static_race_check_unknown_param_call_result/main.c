#include <pthread.h>
int a, g;
void *get(void) { return &g; }
void *thr(void *p) { p = get(); *(int *)p = 1; return 0; }
int main(void) {
  pthread_t t;
  pthread_create(&t, 0, thr, &a);
  g = 2;
  pthread_join(t, 0);
  return 0;
}
