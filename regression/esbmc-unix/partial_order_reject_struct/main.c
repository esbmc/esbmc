#include <pthread.h>
#include <assert.h>
struct s
{
  pthread_attr_t attr;
  int n;
} g;
void *t(void *arg)
{
  g.n = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  assert(g.n == 0);
  return 0;
}
