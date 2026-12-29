#include <assert.h>
#include <pthread.h>

int g, h;
int *a[2] = {&g, &g};

void put(int *v)
{
  a[1] = v;
}

void *t(void *arg)
{
  put(&h);
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  *a[1] = 1;
  pthread_join(id, 0);
  assert(g == 1 || h == 1);
  return 0;
}
