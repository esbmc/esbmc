/* #10990: a call's result is stored in a pointer field of a local that a
 * thread reaches, while the struct's other pointer field is unset. */
#include <assert.h>
#include <pthread.h>
int g;
struct queue
{
  int *head;
  int *tail;
};
int *get(void)
{
  return &g;
}
void *t(void *arg)
{
  struct queue *q = arg;
  *q->tail = 1;
  return 0;
}
int main(void)
{
  pthread_t id;
  struct queue q;
  q.tail = get();
  pthread_create(&id, 0, t, &q);
  pthread_join(id, 0);
  assert(g == 0);
  return 0;
}
