/* #10990: without the second join, main may read st before u writes it. */
#include <pthread.h>
#include <assert.h>
struct s
{
  int a;
  int b;
};
void *t(void *arg)
{
  int *a = arg;
  a[1] = 5;
  return 0;
}
void *u(void *arg)
{
  struct s *p = arg;
  p->b = 3;
  return 0;
}
int main()
{
  int a[2] = {0, 0};
  struct s st = {1, 2};
  pthread_t id, id2;
  pthread_create(&id, 0, t, a);
  pthread_create(&id2, 0, u, &st);
  pthread_join(id, 0);
  assert(a[0] == 0 && a[1] == 5 && st.a == 1 && st.b == 3);
  return 0;
}
