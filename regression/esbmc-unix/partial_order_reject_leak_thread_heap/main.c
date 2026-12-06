/* #10990: the leak check runs at the end of main, which symex runs first. */
#include <pthread.h>
#include <stdlib.h>
void *t(void *arg)
{
  int *q = malloc(sizeof(int));
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
