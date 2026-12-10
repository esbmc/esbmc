#include <assert.h>
#include <pthread.h>

int g[2];
struct s
{
  int x;
} gs;

int one(void)
{
  return 1;
}

void *t(void *arg)
{
  int *p = &g[1];
  g[0] = one();
  gs.x = one();
  *p = one();
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(g[0] == 1 && gs.x == 1 && g[1] == 1);
  return 0;
}
