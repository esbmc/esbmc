#include <assert.h>
#include <pthread.h>

struct fields
{
  unsigned a : 4, b : 8, c : 4;
} s[2];

void set(unsigned char *p)
{
  *p = 0xff;
}

void *run(void *arg)
{
  set((unsigned char *)&s[1] + 1);
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, run, 0);
  pthread_join(id, 0);
  assert(s[1].c == 0);
  return 0;
}
