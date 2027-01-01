#include <pthread.h>

struct cell
{
  char c;
} s[4];

int nondet_int(void);

void set(char *p)
{
  *p = 1;
}

void *run(void *arg)
{
  s[3].c = 3;
  return 0;
}

int main(void)
{
  pthread_t id;
  int i = nondet_int();
  if (i < 0 || i > 2)
    return 0;
  pthread_create(&id, 0, run, 0);
  set(&s[i].c);
  pthread_join(id, 0);
  return 0;
}
