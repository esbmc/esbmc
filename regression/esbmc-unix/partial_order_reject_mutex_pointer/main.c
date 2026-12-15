#include <pthread.h>
struct s
{
  pthread_mutex_t m;
  int x;
};
void *t(void *arg)
{
  struct s *p = arg;
  pthread_mutex_lock(&p->m);
  p->x = 1;
  pthread_mutex_unlock(&p->m);
  return 0;
}
struct s g;
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, &g);
  return 0;
}
