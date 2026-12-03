#include <assert.h>
#include <pthread.h>

int g;

void *t(void *arg)
{
  g = 1;
  return 0;
}

int main(int argc, char **argv)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  assert(g == 0 || g == 1);
  return 0;
}
