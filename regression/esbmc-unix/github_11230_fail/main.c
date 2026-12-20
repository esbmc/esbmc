// Issue #11230: a plain field written through a pointer still races.
#include <pthread.h>
struct S { _Atomic int f; int g; };
struct S s;
struct S *ps = &s;
void *thr(void *arg) {
  (void)arg;
  ps->f = 1;
  ps->g = 1;
  return 0;
}
int main(void) {
  pthread_t id;
  pthread_create(&id, 0, thr, 0);
  ps->f = 2;
  ps->g = 2;
  pthread_join(id, 0);
  return 0;
}
