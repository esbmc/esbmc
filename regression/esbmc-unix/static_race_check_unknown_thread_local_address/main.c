#include <pthread.h>
_Thread_local int tl;
void *thr(void *p) { *(int *)p = 1; return 0; }
int main(void) {
  pthread_t t;
  pthread_create(&t, 0, thr, &tl);
  tl = 2;
  pthread_join(t, 0);
  return 0;
}
