// Issue #11326: gp is written before the thread starts, so &gp->b does not race.
#include <pthread.h>
struct S { int a, b; } s1, s2;
struct S *gp = &s1;
void *t(void *arg) { return &gp->b; }
int main(void)
{
  pthread_t id;
  gp = &s2;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
