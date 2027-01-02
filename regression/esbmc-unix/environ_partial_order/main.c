#include <assert.h>
#include <pthread.h>

extern char **environ;
int seen;

void *look(void *arg)
{
  seen = environ != 0;
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, look, 0);
  pthread_join(id, 0);
  assert(seen == 0 || seen == 1);
  return 0;
}
