/* #10990: accesses to distinct fields and elements of a struct do not race. */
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
  g.b[0] = g.a;
  return 0;
}
