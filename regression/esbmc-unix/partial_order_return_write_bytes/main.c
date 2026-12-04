#include <assert.h>
#include <pthread.h>

int a;
char c;

char one(void)
{
  return 1;
}

void *t(void *arg)
{
  char *p = nondet_int() ? (char *)&a + 1 : &c;
  *p = one();
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(a == 0 || c == 0);
  return 0;
}
