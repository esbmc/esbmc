#include <pthread.h>
#include <stdlib.h>
struct s
{
  int datum;
  struct s *next;
} *A;
void *safe_malloc(size_t size)
{
  void *p = malloc(size);
  if (p == 0)
    abort();
  return p;
}
void *t_fun(void *arg)
{
  A->next->datum++;
  return NULL;
}
int main()
{
  pthread_t t1;
  struct s *p = safe_malloc(sizeof(struct s));
  p->datum = 9;
  A = safe_malloc(sizeof(struct s));
  A->next = p;
  pthread_create(&t1, NULL, t_fun, NULL);
  int x = p->datum;
  return 0;
}
