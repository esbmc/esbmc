/* Symex renames the globals in thread order, so their values after the last
 * thread are not the values the program ends with. */
#include <pthread.h>
#include <stdlib.h>
int *g;
void *t(void *arg)
{
  g = 0;
  return 0;
}
int main(void)
{
  pthread_t id;
  g = malloc(sizeof(int));
  pthread_create(&id, 0, t, 0);
  return 0;
}
