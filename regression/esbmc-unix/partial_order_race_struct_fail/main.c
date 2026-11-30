/* #10990: a read of a field element races with a write to it. */
#include <pthread.h>
struct s
{
  int a;
  int b[2];
} g;
void *t(void *arg)
{
  g.b[1] = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  g.a = 1;
  int l = g.b[1];
  return 0;
}
