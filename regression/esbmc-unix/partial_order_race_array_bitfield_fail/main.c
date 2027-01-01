#include <pthread.h>

struct fields
{
  unsigned a : 4, b : 8, c : 4;
} s[2];

void set(unsigned char *p)
{
  *p = 0xff;
}

// Byte 1 holds the end of b and all of c.
void *run(void *arg)
{
  s[1].c = 3;
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, run, 0);
  set((unsigned char *)&s[1] + 1);
  pthread_join(id, 0);
  return 0;
}
