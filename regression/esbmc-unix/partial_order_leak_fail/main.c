/* #10990: --partial-order added no leak check at the end of the program. */
#include <pthread.h>
#include <stdlib.h>
void *worker(void *arg)
{
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, worker, 0);
  int *p = malloc(sizeof(int));
  pthread_join(id, 0);
  return 0;
}
