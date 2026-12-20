/* #10990: two threads write through a pointer field of a heap struct, which
 * points into the struct itself; main writes after the join. */
#include <pthread.h>
#include <stdlib.h>
struct node
{
  int *read;
  int buffer[2];
};
struct node *head;
void *t(void *arg)
{
  *head->read = 2;
  return 0;
}
int main(void)
{
  pthread_t id;
  head = malloc(sizeof(struct node));
  if (!head)
    return 0;
  head->read = head->buffer;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  *head->read = 1;
  return 0;
}
