// Issue #11326: &gp->b reads gp, which races with the write in main.
#include <pthread.h>
struct S { int a, b; } s1, s2;
struct S *gp = &s1;
void *t(void *arg) { return &gp->b; }
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  gp = &s2;
  pthread_join(id, 0);
  return 0;
}
