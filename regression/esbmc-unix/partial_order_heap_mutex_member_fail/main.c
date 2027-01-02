/* #10990: as partial_order_heap_mutex_member, but one thread moves to the
   next element after its lock, as goblint-regression/06-symbeq_14 does, so
   the two updates of A[1] hold different mutexes. */
#include <pthread.h>
#include <stdlib.h>
#include <stddef.h>
#include <assert.h>
struct s
{
  int datum;
  pthread_mutex_t mutex;
  int list;
} *A;
void update(int *p, int step)
{
  struct s *s = (struct s *)((char *)p - offsetof(struct s, list));
  pthread_mutex_lock(&s->mutex);
  s += step;
  int v = s->datum;
  s->datum = v + 1;
  s -= step;
  pthread_mutex_unlock(&s->mutex);
}
void *t(void *arg)
{
  update(&A[0].list, 1);
  return 0;
}
int main()
{
  A = malloc(2 * sizeof(struct s));
  if (!A)
    return 0;
  A[0].datum = 0;
  A[1].datum = 0;
  pthread_mutex_init(&A[0].mutex, 0);
  pthread_mutex_init(&A[1].mutex, 0);
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  update(&A[1].list, 0);
  pthread_join(a, 0);
  assert(A[1].datum == 2);
  return 0;
}
