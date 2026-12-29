/* #10990: a thread gets the address of a field of a heap struct. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
struct s
{
  int a;
  int b;
};
void *t(void *arg)
{
  *(int *)arg = 2;
  return 0;
}
int main(void)
{
  pthread_t id;
  struct s *p = malloc(sizeof(struct s));
  if (!p)
    return 0;
  p->a = 1;
  p->b = 1;
  pthread_create(&id, 0, t, &p->b);
  pthread_join(id, 0);
  assert(p->a == 1 && p->b == 2);
  return 0;
}
