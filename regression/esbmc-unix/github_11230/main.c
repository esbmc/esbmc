// Issue #11230
#include <pthread.h>
struct S { _Atomic int f; };
struct S s;
struct S *ps = &s;
void *thr(void *arg) {
  (void)arg;
  ps->f = 1;
  return 0;
}
int main(void) {
  pthread_t id;
  pthread_create(&id, 0, thr, 0);
  ps->f = 2;
  pthread_join(id, 0);
  return 0;
}
