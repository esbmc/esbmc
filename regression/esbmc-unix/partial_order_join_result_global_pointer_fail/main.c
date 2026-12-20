#include <pthread.h>
int g;
void *p = &g;
void *t(void *arg) { return 0; }
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, &p);
  *(int *)p = 1;
  return 0;
}
