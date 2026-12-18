#include <pthread.h>
#include <assert.h>

const char *msg = "abc" + 1;

void *t(void *arg)
{
  msg = "xyz";
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  assert(*msg == 'b' || *msg == 'x');
  pthread_join(id, 0);
  return 0;
}
