/* #10990: two threads update a heap struct under its two different
   mutexes, each reached through a pointer to the struct. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
struct s
{
  int datum;
  pthread_mutex_t a;
  pthread_mutex_t b;
} *A;
void *t(void *arg)
{
  struct s *s = A;
  pthread_mutex_lock(&s->a);
  int v = s->datum;
  s->datum = v + 1;
  pthread_mutex_unlock(&s->a);
  return 0;
}
int main()
{
  A = malloc(2 * sizeof(struct s));
  if (!A)
    return 0;
  A->datum = 0;
  pthread_mutex_init(&A->a, 0);
  pthread_mutex_init(&A->b, 0);
  pthread_t th;
  pthread_create(&th, 0, t, 0);
  struct s *s = A;
  pthread_mutex_lock(&s->b);
  int v = s->datum;
  s->datum = v + 1;
  pthread_mutex_unlock(&s->b);
  pthread_join(th, 0);
  assert(A->datum == 2);
  return 0;
}
