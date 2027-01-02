#include <pthread.h>
#include <stdlib.h>
int *p;
int **pp = &p;
void *t(void *arg) { return 0; }
int main(void)
{
  pthread_t id;
  *pp = malloc(sizeof(int));
  pthread_create(&id, 0, t, 0);
  *p = 1;
  pthread_join(id, 0);
  return 0;
}
