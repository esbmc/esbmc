/* #10990: a heap struct, set up by a callee, holds a pointer that a thread
 * changes; main writes through it before the join. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int g1, g2;
struct node
{
  int *p;
  int v;
};
struct node *head;
struct node *init(struct node *n)
{
  n->p = &g1;
  n->v = 0;
  return n;
}
void *t(void *arg)
{
  head->p = &g2;
  return 0;
}
int main(void)
{
  pthread_t id;
  struct node *n = malloc(sizeof(struct node));
  if (!n)
    return 0;
  head = init(n);
  pthread_create(&id, 0, t, 0);
  *head->p = 1;
  pthread_join(id, 0);
  assert(g1 + g2 == 1);
  return 0;
}
