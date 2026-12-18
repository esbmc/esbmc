#include <pthread.h>
#include <assert.h>

struct device
{
  int minor;
  const char *name;
};

struct device dev = {144, "nvram"};

void *t(void *arg)
{
  assert(dev.name[0] == 'n');
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  dev.name = "null";
  pthread_join(id, 0);
  return 0;
}
